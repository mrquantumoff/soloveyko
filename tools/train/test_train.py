#!/usr/bin/env python3
"""Unit tests for the fine-tuning scripts in tools/train."""
import json, pathlib, tempfile, unittest, unittest.mock

import dataset, evaluate, songs


def _song(id: str, artist: str, title: str, text: str, *, score=-1.0, isrc=None, versions=1, lang="en"):
    words = text.split()
    line = {"raw": text, "text": text.lower(), "at": 0, "start": 0, "end": max(60, 10 * len(words)), "score": score,
            "words": [[i * 10, i * 10 + 8] for i in range(len(words))]}
    v = {"lines": [line], "score": score, "lang": lang, "timed": True}
    vs = {"apple": v} if versions == 1 else {"apple": v, "lrclib": v}
    return {"id": id, "artist": artist, "title": title, "isrc": isrc, "frames": 1000, "versions": vs}


class TrainToolsTest(unittest.TestCase):
    def test_language_detects_turkish_german_and_cyrillic(self):
        self.assertEqual(songs.language("Ağırlaşıyor başım, gözlerim kapalı, ışık yok!"), "tr")
        self.assertEqual(songs.language("İSTANBUL'DA HER ŞEY GÜZEL, SEN BENİM İÇİN"), "tr")
        self.assertEqual(songs.language("Ich weiß nicht, ob das ein Traum ist, aber wir sind hier"), "de")
        self.assertEqual(songs.language("Привіт, як справи? Їдемо далі... 123!!!"), "uk")
        self.assertEqual(songs.language("Привет, как дела? Едем дальше... 123!!!"), "ru")
        self.assertEqual(songs.language("Yeah I got the racks on me right now"), "en")

    def test_split_is_deterministic_on_language_ties(self):
        # An artist with 1 English and 1 Turkish song must never flip across orderings.
        a = songs.split({"1": ("Mor ve Ötesi", "en"), "2": ("Mor ve Ötesi", "tr")})
        b = songs.split({"2": ("Mor ve Ötesi", "tr"), "1": ("Mor ve Ötesi", "en")})
        self.assertEqual(a, b)

    def test_split_groups_artists_case_insensitively(self):
        s = {str(i): ("ArtistX" if i % 2 else "artistx", "en") for i in range(20)}
        parts = songs.split(s)
        self.assertEqual(len(set(parts.values())), 1)

    def test_known_artists_keep_remaining_songs_in_train(self):
        s = {f"c{i}": ("Known", "en") for i in range(20)} | {f"o{i}": (f"Other{i}", "en") for i in range(40)}
        with unittest.mock.patch.object(songs, "KNOWN", {"Known": 12}):
            parts = songs.split(s)
        known_parts = {parts[f"c{i}"] for i in range(20)}
        self.assertEqual(known_parts, {"train", "known"})

    def test_artists_extracts_collaborators_and_features(self):
        got = songs.artists("Ken Carson & Destroy Lonely", "Track (feat. Don Toliver & Travis Scott)")
        self.assertEqual(got, {"ken carson", "destroy lonely", "don toliver", "travis scott"})

    def test_read_deduplicates_held_out_and_blocks_featured_leakage_and_bad_agree(self):
        # Build enough artists so one lands in dev/test deterministically.
        rows = []
        for i in range(25):
            name = f"Artist{i}"
            rows.append(_song(f"a{i}", name, f"Song {i}", f"unique lyrics alpha beta gamma delta epsilon zeta {i}", isrc=f"ISRC{i}"))
        # Check which artist landed in dev or test.
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "aligned.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            first = dataset.read(p)
            held = next(s for s in first.values() if s["split"] in ("dev", "test"))
            train_artist = next(s["artist"] for s in first.values() if s["split"] == "train")

            # Add: duplicate ISRC in held-out, featured leak in train, and an agree=True garbage line (-12.0).
            rows.append(_song("dup-held", held["artist"], "Song Dup", "different words one two three four five six seven", isrc=held["isrc"], score=-2.0))
            rows.append(_song("feat-leak", train_artist, f"Collab (feat. {held['artist']})", "brand new verse words eight nine ten eleven twelve"))
            bad_agree = _song("bad-agree", train_artist, "Garbage Line", "(キラキラキラ)", score=-12.0, versions=2)
            bad_agree["versions"]["apple"]["score"] = -1.0
            bad_agree["versions"]["lrclib"]["score"] = -1.0
            rows.append(bad_agree)

            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            got = dataset.read(p)
            self.assertFalse(got["dup-held"]["ok"], "duplicate ISRC in held-out split must be dropped")
            self.assertFalse(got["feat-leak"]["ok"], "train song featuring a held-out artist must be dropped")
            self.assertFalse(got["bad-agree"]["lines"][0]["ok"], "agree=True line below BAD_AGREE_LINE must be dropped")

    def test_spell_skips_unk_and_blank(self):
        letters = {0: "<blank>", 1: "|", 2: "<unk>", 3: "a", 4: "b"}
        self.assertEqual(evaluate.spell([0, 3, 3, 2, 1, 4, 0], letters), "a b")

    def test_lateness_ignores_onsets_in_padding(self):
        import torch, train

        # Batch of 2 clips: clip 0 has length 5, clip 1 has length 10.
        # Clip 0 has an onset at t=6 (in its padding, though < len(logp)=10).
        logp = torch.full((10, 2, 5), -10.0)
        logp[2, 0, 3] = 0.0
        logp[6, 0, 4] = -10.0  # padding frame for clip 0 — must be ignored!
        c0 = train.Clip("s0", dataset.Cut(0, 6, "ab", [(2, 0), (6, 1)]), 1.0)
        c1 = train.Clip("s1", dataset.Cut(0, 11, "ab", []), 1.0)
        targets = [torch.tensor([3, 4]), torch.tensor([3, 4])]
        loss = train.lateness(logp, [c0, c1], targets, lengths=[5, 10])
        self.assertAlmostEqual(loss.item(), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
