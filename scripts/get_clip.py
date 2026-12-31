"""Download the demo clip from Wikimedia Commons into data/clip.

"Kabaddi-japan-2015-10-4.webm" by Nesnad, CC BY-SA 4.0
https://commons.wikimedia.org/wiki/File:Kabaddi-japan-2015-10-4.webm
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://upload.wikimedia.org/wikipedia/commons/5/53/Kabaddi-japan-2015-10-4.webm"
SHA256 = "4497359eca37469d33f59c62b10d7737fb27e602350f661f3f584e26b4cf99f3"
TARGET = Path(__file__).parent.parent / "data/clip/kabaddi-japan-2015-10-4.webm"


def main() -> int:
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print(f"{TARGET} is ready")
        return 0
    # Wikimedia refuses the default name of urllib.
    request = urllib.request.Request(URL, headers={"User-Agent": "raid3d-clip-download/1.0"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        data = answer.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        print("The file changed on Wikimedia Commons. Check it before you use it.", file=sys.stderr)
        return 1
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)
    print(f"Saved {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
