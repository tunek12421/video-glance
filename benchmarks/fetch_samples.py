"""Download the public-domain test material used by the benchmarks into benchmarks/samples/ (not committed).

Every file comes from Wikimedia Commons, where its page states the license. Each download is checked against a SHA-256;
run `python benchmarks/fetch_samples.py --print-hashes` to list the hashes of what you downloaded.

    python benchmarks/fetch_samples.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE / "samples"
UA = {"User-Agent": "video-glance-benchmarks/0.1 (open-source test material download)"}
BASE = "https://upload.wikimedia.org/wikipedia/commons/"

# name: (path under BASE, Commons page title, license on that page, sha256 or None, what it is)
SAMPLES = {
    "nasa-minute-2025-09-19.webm": ("1/14/NASA_Minute_Sept_19%2C_2025.webm", "File:NASA Minute Sept 19, 2025.webm", "Public domain (NASA)",
                                    "f40389e3ff0b5ccf2dc6bb9ae5e9267cde4ef49d344960e8694b6fd1d37486aa", "edited news video: many shots, narration and music"),
    "moon-transit-of-sun.ogv": ("2/29/Moon_transit_of_sun_large.ogv", "File:Moon transit of sun large.ogv", "Public domain (NASA)",
                                "33438879de75e4f0fd4388fc5150faaad1002f508cd45ed2b212227cf535897f", "one continuous take, no sound: nothing in it should be a cut"),
    "nasa-hrp-physical-performance.webm": ("1/17/NASA_HRP_One-Year_Mission-_Physical_Performance.webm",
                                           "File:NASA HRP One-Year Mission- Physical Performance.webm", "Public domain (NASA)", "497269cb9561e5c5016816d18551f34d34f29c1c3b43d091573fbc9cbb4a0ed5",
                                           "interview and b-roll with speech"),
    "librivox-munsell-02.mp3": ("", "File:Albert Henry Munsell - A Color Notation (LibriVox) 02.mp3", "CC0 (LibriVox reading)", "d2e3471ba9bb4b771fbab5ebfbca27db5156399d2ee660e1d434150032544367",
                                "read speech, no music"),
    "musopen-morning.ogg": ("", "File:Musopen - Morning.ogg", "Public domain (Musopen)", "3207072ffef9f65f9a4a78c2ddc5afdd1c5b4c61b83ab092da3d6a87852e4996", "orchestral music"),
    "musopen-mountain-king.ogg": ("", "File:Musopen - In the Hall Of The Mountain King.ogg", "Public domain (Musopen)", "3bfa7424d3a148f1482a44688b77eb9138a7cea6cff7474799f1329181ab3342", "orchestral music"),
    "army-band-auld-lang-syne.mp3": ("", "File:Auld lang syne by the US Army Band.mp3", "Public domain (US government work)", "5bb1c5015dce06170f8e25ba01d7426d214820fdabfd0790a7cfb349780340b6", "brass band"),
}


def commons_url(title: str) -> str:
    """The direct file URL of a Commons file page, through Special:FilePath (it redirects to the upload server)."""
    return "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.request.quote(title.removeprefix("File:").replace(" ", "_"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    DEST.mkdir(exist_ok=True)
    for name, (path, title, lic, digest, what) in SAMPLES.items():
        f = DEST / name
        if not f.exists():
            url = BASE + path if path else commons_url(title)
            print(f"downloading {name}  ({lic})  <- {title}")
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(f, "wb") as out:
                while block := r.read(1 << 20):
                    out.write(block)
        got = sha256(f)
        if "--print-hashes" in sys.argv:
            print(f"{name}: {got}")
        elif digest and got != digest:
            raise SystemExit(f"{name}: SHA-256 {got} is not the expected {digest}")
    print("samples in", DEST)


if __name__ == "__main__":
    main()
