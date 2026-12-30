"""Build `docs/SlipSolve-manual.pdf` and the scripts in `examples/manual` from `manual.md`.

    pip install markdown weasyprint
    python manual/build.py [--fonts FOLDER]

With `--fonts`, the font files (.otf, .ttf) in that folder are used: Source Sans 3, Source Serif 4 and Source Code Pro
give the published look. Without them the system's fonts stand in.

A listing in `manual.md` is marked `<!-- run: folder group [file.py] -->`: the folder of `examples/manual/make_data.py` it
runs in, the group of listings it follows on from, and the script it belongs to.
"""
import argparse
import re
from pathlib import Path

import markdown
from weasyprint import CSS, HTML
from weasyprint.text.fonts import FontConfiguration

HERE = Path(__file__).resolve().parent
LISTING = re.compile(r"<!-- run: \S+ \S+(?: (\S+\.py))? -->\n```python\n(.*?)\n```", re.S)
FAMILIES = {"SourceSans3": "Source Sans 3", "SourceSerif4": "Source Serif 4", "SourceCodePro": "Source Code Pro"}


def font_faces(folder):
    """A `@font-face` rule for each font file, its weight and slope read from the file's name."""
    rules = []
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix in (".otf", ".ttf")):
        family, _, style = path.stem.partition("-")
        weight = 600 if "Semibold" in style else 400
        slope = "italic" if style.endswith("It") else "normal"
        rules.append(f'@font-face {{ font-family: "{FAMILIES.get(family, family)}"; font-weight: {weight}; '
                     f'font-style: {slope}; src: url("{path.resolve().as_uri()}"); }}')
    return "\n".join(rules)


def scripts(text):
    """`{file name: code}` of the manual's full scripts, the listings of one file joined."""
    parts = {}
    for name, code in LISTING.findall(text):
        if name:
            parts.setdefault(name, []).append(code)
    start, end = parts["slip_inversion.py"][0], "print(obs)"          # the dike's script begins as this one does
    parts["dike.py"].insert(0, start[:start.index(end) + len(end)])
    head = "# A script of the user manual, written by manual/build.py from manual/manual.md.\n"
    return {name: head + "\n\n".join(code) + "\n" for name, code in parts.items()}


def page(text):
    """The manual as HTML: a picture on its own line becomes a figure, its text the caption."""
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "attr_list", "toc", "sane_lists"])

    def figure(match):
        tag = match.group(1)
        caption = re.search(r'alt="([^"]*)"', tag).group(1)
        kind = re.search(r'class="([^"]*)"', tag)
        return f'<figure class="{kind.group(1) if kind else ""}">{tag}<figcaption>{caption}</figcaption></figure>'

    def listing(match):                                # a short one stays on one page; printed output may wrap
        kinds = ["short"] * (match.group(2).count("\n") < 26) + ["output"] * ("language-text" in match.group(1))
        return f'<pre class="{" ".join(kinds)}">{match.group(1)}{match.group(2)}</code></pre>'

    html = re.sub(r"<p>(<img [^>]*>)</p>", figure, html)
    html = re.sub(r"<pre>(<code[^>]*>)(.*?)</code></pre>", listing, html, flags=re.S)
    return ('<html lang="en"><head><title>SlipSolve user manual</title><meta name="author" content="Yuri Fialko">'
            f"</head><body>{html}</body></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fonts", type=Path)
    parser.add_argument("--out", type=Path, default=HERE.parent / "docs" / "SlipSolve-manual.pdf")
    args = parser.parse_args()
    text = (HERE / "manual.md").read_text(encoding="utf-8")
    fonts = FontConfiguration()
    sheets = [CSS(filename=str(HERE / "style.css"), font_config=fonts)]
    if args.fonts:
        sheets.insert(0, CSS(string=font_faces(args.fonts), font_config=fonts))
    HTML(string=page(text), base_url=str(HERE / "figures") + "/").write_pdf(
        args.out, stylesheets=sheets, font_config=fonts, optimize_images=True)
    for name, code in scripts(text).items():
        (HERE.parent / "examples" / "manual" / name).write_text(code, encoding="utf-8")
    print(f"wrote {args.out} and {len(scripts(text))} scripts")


if __name__ == "__main__":
    main()
