"""Libertinus Serif with TrueType outlines, for the figures.

    python figures/fonts/make_ttf.py          # reads the three .otf files of this folder, writes the .ttf beside each

With pdf.fonttype 42 matplotlib 3.10 writes every font into the PDF as a TrueType program (/FontFile2). Libertinus is
distributed as OpenType with CFF outlines, which is not a TrueType program: poppler warns about the mismatch, and a strict
reader may refuse the font. This script converts the cubic curves to quadratic ones, at most half a unit of 1,000 per em
from the original, and changes nothing else: names, widths, kerning and character map are those of the .otf files. The
licence (OFL.txt) covers the converted files as well.
"""
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

HERE = Path(__file__).resolve().parent
MAX_ERR = 0.5                                             # units per em: 1,000


def convert(src, dest):
    font = TTFont(src, recalcTimestamp=False)
    order, glyphs = font.getGlyphOrder(), font.getGlyphSet()
    widths = {g: font["hmtx"][g][0] for g in order}
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for g in order:
        pen = TTGlyphPen(glyphs)
        glyphs[g].draw(Cu2QuPen(pen, MAX_ERR, reverse_direction=True))
        glyf.glyphs[g] = pen.glyph()
    font["loca"], font["glyf"] = newTable("loca"), glyf
    for table in ("CFF ", "VORG"):
        if table in font:
            del font[table]
    glyf.compile(font)                                    # sets the bounding boxes
    for g in order:                                       # the width stays, the left side bearing is that of the outline
        font["hmtx"][g] = (widths[g], getattr(glyf[g], "xMin", 0))
    maxp = font["maxp"] = newTable("maxp")
    maxp.tableVersion, maxp.numGlyphs = 0x00010000, len(order)
    maxp.maxZones = 1
    for name in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                 "maxSizeOfInstructions", "maxComponentElements", "maxPoints", "maxContours", "maxCompositePoints",
                 "maxCompositeContours", "maxComponentDepth"):
        setattr(maxp, name, 0)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font.sfntVersion = "\x00\x01\x00\x00"
    font.save(dest)
    return len(order)


if __name__ == "__main__":
    for otf in sorted(HERE.glob("LibertinusSerif-*.otf")):
        n = convert(otf, otf.with_suffix(".ttf"))
        print(f"{otf.name} -> {otf.stem}.ttf, {n} glyphs")
