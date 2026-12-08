use cmm_memory::{ContinuousMemoryEngine, MemoryKind, RememberRequest};

fn main() {
    let mut engine = ContinuousMemoryEngine::default_agent();
    engine.remember(RememberRequest {
        content: "Use bun as the package manager for the web app.".into(),
        namespace: "webapp".into(),
        kind: MemoryKind::Preference,
        key: Some("package_manager".into()),
        tags: vec![],
        importance: 0.9,
    });

    for memory in engine.recall("Which package manager?", Some("webapp"), 3, false) {
        println!("{}", memory.content);
    }
}
