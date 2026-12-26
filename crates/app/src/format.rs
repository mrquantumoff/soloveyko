//! Times and sizes as the UI writes them.

/// `m:ss.cc`
pub fn clock(t: f64) -> String {
    let hundredths = (t * 100.0).round() as u64;
    format!("{}:{:02}.{:02}", hundredths / 6000, hundredths / 100 % 60, hundredths % 100)
}

/// `m:ss`
pub fn minutes(t: f64) -> String {
    let seconds = t.round() as u64;
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

pub fn bytes(n: u64) -> String {
    let n = n as f64;
    match n {
        _ if n >= 1e9 => format!("{:.1} GB", n / 1e9),
        _ if n >= 1e6 => format!("{:.0} MB", n / 1e6),
        _ => format!("{:.0} KB", n / 1e3),
    }
}

pub fn megabytes(mb: u64) -> String {
    let gb = mb as f64 / 1024.0;
    if mb < 10_240 { format!("{gb:.1} GB") } else { format!("{gb:.0} GB") }
}

pub fn plural(n: usize, one: &str) -> String {
    if n == 1 { format!("1 {one}") } else { format!("{n} {one}s") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_carry_into_the_next_minute() {
        assert_eq!([clock(0.0), clock(59.999), clock(75.5)], ["0:00.00", "1:00.00", "1:15.50"]);
        assert_eq!([minutes(59.6), minutes(200.0)], ["1:00", "3:20"]);
    }

    #[test]
    fn sizes_take_the_largest_fitting_unit() {
        assert_eq!([bytes(4_200_000_000), bytes(63_400_000), bytes(9_100)], ["4.2 GB", "63 MB", "9 KB"]);
        assert_eq!([megabytes(1536), megabytes(16_384)], ["1.5 GB", "16 GB"]);
    }
}
