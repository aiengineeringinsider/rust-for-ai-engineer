//! A minimal, production-shaped agent executor: typed tools, a bounded loop,
//! per-tool timeouts, an approval gate for side effects, and a persisted trace.
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AgentError {
    #[error("unknown tool: {0}")]
    UnknownTool(String),
    #[error("tool {0} timed out")]
    ToolTimeout(String),
    #[error("tool {0} failed: {1}")]
    ToolFailed(String, String),
    #[error("step budget of {0} exhausted")]
    BudgetExhausted(usize),
    #[error("action {0} requires human approval")]
    NeedsApproval(String),
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    /// True when the tool changes the outside world (sends, writes, pays).
    fn has_side_effects(&self) -> bool {
        false
    }
    async fn call(&self, args: Value) -> Result<Value, String>;
}

/// What the model decided to do next. In production this is parsed from the
/// LLM's structured (JSON) tool-call output and validated against a schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    CallTool { tool: String, args: Value },
    Finish { answer: String },
}

/// The planner is the LLM. A trait keeps the executor testable.
#[async_trait]
pub trait Planner: Send + Sync {
    async fn next_action(&self, goal: &str, trace: &[Step]) -> Action;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step {
    pub action: Action,
    pub observation: Value,
}

/// Agent state is plain data: it serializes to JSON for persistence, so a run
/// can resume after a crash or wait for a human without holding a thread.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct AgentState {
    pub goal: String,
    pub trace: Vec<Step>,
    pub answer: Option<String>,
}

pub struct Executor {
    tools: HashMap<&'static str, Arc<dyn Tool>>,
    max_steps: usize,
    tool_timeout: Duration,
    approved_side_effects: bool,
}

impl Executor {
    pub fn new(max_steps: usize, tool_timeout: Duration) -> Self {
        Self {
            tools: HashMap::new(),
            max_steps,
            tool_timeout,
            approved_side_effects: false,
        }
    }

    pub fn register(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.insert(tool.name(), tool);
        self
    }

    pub fn with_approval(mut self, approved: bool) -> Self {
        self.approved_side_effects = approved;
        self
    }

    pub async fn run(
        &self,
        planner: &dyn Planner,
        goal: &str,
    ) -> Result<AgentState, AgentError> {
        let mut state =
            AgentState { goal: goal.to_string(), ..Default::default() };
        for _ in 0..self.max_steps {
            let action = planner.next_action(goal, &state.trace).await;
            let observation = match &action {
                Action::Finish { answer } => {
                    state.answer = Some(answer.clone());
                    state.trace.push(Step { action, observation: Value::Null });
                    return Ok(state);
                }
                Action::CallTool { tool, args } => {
                    let t = self
                        .tools
                        .get(tool.as_str())
                        .ok_or_else(|| AgentError::UnknownTool(tool.clone()))?;
                    if t.has_side_effects() && !self.approved_side_effects {
                        return Err(AgentError::NeedsApproval(tool.clone()));
                    }
                    match tokio::time::timeout(
                        self.tool_timeout,
                        t.call(args.clone()),
                    )
                    .await
                    {
                        Err(_) => {
                            return Err(AgentError::ToolTimeout(tool.clone()));
                        }
                        // Tool errors go back to the model as observations so it can recover.
                        Ok(Err(e)) => json!({ "error": e }),
                        Ok(Ok(v)) => v,
                    }
                }
            };
            state.trace.push(Step { action, observation });
        }
        Err(AgentError::BudgetExhausted(self.max_steps))
    }
}
