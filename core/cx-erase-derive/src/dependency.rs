use std::path::Path;
use syn::Ident;
use toml::Value;

pub(super) fn ident(package: &str) -> Ident {
    let name = std::env::var_os("CARGO_MANIFEST_DIR")
        .and_then(|dir| {
            let dir = Path::new(&dir);
            let local = manifest(dir)?;
            dependency_name(&local, package, || workspace(dir, &local))
        })
        .unwrap_or_else(|| package.to_owned())
        .replace('-', "_");
    syn::parse_str(&name).unwrap_or_else(|_| quote::format_ident!("r#{}", name))
}

fn manifest(dir: &Path) -> Option<Value> {
    std::fs::read_to_string(dir.join("Cargo.toml"))
        .ok()?
        .parse()
        .ok()
}

fn workspace(dir: &Path, local: &Value) -> Option<Value> {
    if let Some(path) = local
        .get("package")?
        .get("workspace")
        .and_then(Value::as_str)
    {
        return manifest(&dir.join(path));
    }
    dir.ancestors()
        .filter_map(manifest)
        .find(|m| m.get("workspace").is_some())
}

fn dependency_name(
    local: &Value,
    package: &str,
    workspace: impl Fn() -> Option<Value>,
) -> Option<String> {
    let mut root = None;
    let targets = local
        .get("target")
        .and_then(Value::as_table)
        .into_iter()
        .flat_map(|t| t.values());
    for table in std::iter::once(local).chain(targets) {
        let tables = [
            table.get("dependencies"),
            table
                .get("dev-dependencies")
                .or_else(|| table.get("dev_dependencies")),
            table
                .get("build-dependencies")
                .or_else(|| table.get("build_dependencies")),
        ];
        for deps in tables.into_iter().flatten() {
            let Some(deps) = deps.as_table() else {
                continue;
            };
            for (key, dep) in deps {
                let spec = if dep.get("workspace").and_then(Value::as_bool) == Some(true) {
                    root.get_or_insert_with(&workspace)
                        .as_ref()
                        .and_then(|m| m.get("workspace")?.get("dependencies")?.get(key))
                        .unwrap_or(dep)
                } else {
                    dep
                };
                if spec.get("package").and_then(Value::as_str).unwrap_or(key) == package {
                    return Some(key.clone());
                }
            }
        }
    }
    None
}

#[test]
fn finds_direct_and_inherited_aliases() {
    let local = r#"
        [dependencies]
        wipe = { package = "cx-erase", version = "0.1" }
        keys.workspace = true
    "#
    .parse()
    .unwrap();
    let workspace = || {
        "[workspace.dependencies.keys]\npackage = 'cx-core'"
            .parse()
            .ok()
    };

    assert_eq!(
        dependency_name(&local, "cx-erase", workspace).as_deref(),
        Some("wipe")
    );
    assert_eq!(
        dependency_name(&local, "cx-core", workspace).as_deref(),
        Some("keys")
    );
}

#[test]
fn accepts_legacy_dependency_tables() {
    for name in ["dev_dependencies", "build_dependencies"] {
        let local = format!("[{name}]\nwipe = {{ package = 'cx-erase', version = '0.1' }}")
            .parse()
            .unwrap();
        assert_eq!(
            dependency_name(&local, "cx-erase", || None).as_deref(),
            Some("wipe")
        );
    }
}
