//! Song links: telling them from file paths, and what a downloaded song adds to the document.

use soloveyko_core::lyrics::SongInfo;
use soloveyko_core::remote::{Track, Video};

/// A song link rather than a file path: Spotify, YouTube or anything else yt-dlp reads.
pub fn is_link(source: &str) -> bool {
    let source = source.trim().to_ascii_lowercase();
    ["http://", "https://", "spotify:track:"].iter().any(|scheme| source.starts_with(scheme))
}

/// Pasted text split into links, one per line or separated by spaces.
pub fn split_links(text: &str) -> Vec<String> {
    let mut links: Vec<String> = Vec::new();
    for link in text.split_whitespace().filter(|s| is_link(s)) {
        if !links.iter().any(|l| l == link) {
            links.push(link.to_string());
        }
    }
    links
}

/// Which YouTube upload stands in for a Spotify track, and how its length compares.
pub fn match_note(track: &Track, matched: &Video) -> String {
    let delta = track.duration.map_or(0.0, |d| matched.duration - d);
    let length = if delta.abs() < 0.5 {
        "the same length as on Spotify".to_string()
    } else {
        format!("{:.1} s {} than on Spotify", delta.abs(), if delta > 0.0 { "longer" } else { "shorter" })
    };
    let channel = if matched.channel.is_empty() { "YouTube" } else { &matched.channel };
    format!("Using “{}” from {channel}, {length}.", matched.title)
}

/// Fills an empty title and artist list from the link, keeping anything the lyrics already name.
/// None when there is nothing to fill.
pub fn with_track_info(info: &SongInfo, track: &Track) -> Option<SongInfo> {
    let mut filled = info.clone();
    if filled.title.is_empty() {
        filled.title = track.title.clone();
    }
    if filled.artists.is_empty() {
        filled.artists = track.artists.clone();
    }
    (filled != *info).then_some(filled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track() -> Track {
        Track { title: "Song".into(), artists: vec!["Artist".into()], duration: Some(200.0), name: "Artist - Song".into() }
    }

    #[test]
    fn links_are_told_from_paths() {
        let sources = ["https://youtu.be/x", "spotify:track:abc", "/home/me/song.mp3", "C:\\song.mp3"];
        assert_eq!(sources.map(is_link), [true, true, false, false]);
    }

    #[test]
    fn pasted_links_are_split_without_duplicates_or_junk() {
        assert_eq!(split_links("https://a.com/1\n  https://a.com/2 hello\nhttps://a.com/1"), ["https://a.com/1", "https://a.com/2"]);
    }

    #[test]
    fn the_youtube_stand_in_is_described() {
        let matched = Video { url: "u".into(), title: "Song (Official Audio)".into(), channel: "Artist - Topic".into(), duration: 201.2, thumbnail: None };
        assert_eq!(match_note(&track(), &matched), "Using “Song (Official Audio)” from Artist - Topic, 1.2 s longer than on Spotify.");
    }

    #[test]
    fn only_an_empty_title_and_artist_list_are_filled() {
        let filled = with_track_info(&SongInfo::default(), &track()).unwrap();
        assert_eq!((filled.title.as_str(), filled.artists.as_slice()), ("Song", &["Artist".to_string()][..]));
        let named = SongInfo { title: "Mine".into(), ..SongInfo::default() };
        let filled = with_track_info(&named, &track()).unwrap();
        assert_eq!((filled.title.as_str(), filled.artists.as_slice()), ("Mine", &["Artist".to_string()][..]));
        assert_eq!(with_track_info(&filled, &track()), None);
    }
}
