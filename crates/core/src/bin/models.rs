//! `models list`, `models inspect <link>...`, `models add <link>...` and `models download <id>...` against the
//! app's model directory.

use std::sync::atomic::AtomicBool;

use anyhow::{Result, bail};
use soloveyko_core::{hub, models};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("list") | None => {
            println!("models dir: {}", models::models_dir().display());
            for m in models::all() {
                println!("{:16} {:>7.2} GB  installed={}  {}", m.id, m.download_bytes() as f64 / 1e9, m.installed(), m.name);
            }
        }
        Some("download") => {
            let cancel = AtomicBool::new(false);
            for id in &args[1..] {
                let Some(m) = models::get(id) else { bail!("unknown model {id}") };
                let mut last = 0;
                m.download(&cancel, &mut |done, total| {
                    let pct = done * 100 / total.max(1);
                    if pct != last {
                        last = pct;
                        eprint!("\r{id}: {pct}%");
                    }
                })?;
                eprintln!("\r{id}: done      ");
            }
        }
        Some("inspect") => {
            for source in &args[1..] {
                println!("{:#?}", hub::inspect(source)?);
            }
        }
        Some("add") => {
            for source in &args[1..] {
                println!("{}", hub::add(source)?.id);
            }
        }
        Some(other) => bail!("unknown command {other}"),
    }
    Ok(())
}
