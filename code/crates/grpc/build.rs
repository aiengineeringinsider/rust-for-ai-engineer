fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Point prost at the vendored protoc unless the caller set PROTOC.
    if std::env::var_os("PROTOC").is_none() {
        // SAFETY: build scripts are single-threaded at this point.
        unsafe {
            std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path()?)
        };
    }
    tonic_prost_build::compile_protos("proto/embed.proto")?;
    Ok(())
}
