fn validate(src: &str) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
}

#[test]
fn fractal_wgsl_validates() {
    validate(include_str!("../src/fractal.wgsl"));
}

#[test]
fn blit_wgsl_validates() {
    validate(include_str!("../src/blit.wgsl"));
}
