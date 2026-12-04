fn main() {
    let info = soloveyko_core::system::detect();
    println!("{}", serde_json::to_string_pretty(&info).unwrap());
    for (m, fit, why) in soloveyko_core::system::fits(&info) {
        println!("{:16} {:12} {why}", m.id, format!("{fit:?}"));
    }
}
