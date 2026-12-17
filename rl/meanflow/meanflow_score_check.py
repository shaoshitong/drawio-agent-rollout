"""Offline regression checks with generated geometry and no dataset dependency."""

from io import BytesIO
import unittest
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from drawio.compiler import meanflow_crop as crop
import meanflow_adapter as adapter
from meanflow_score import Item, score

CANVAS = (180, 110)


def diagram(colour="#267177", count=2, dx=0, image=False):
    model = ET.Element("mxGraphModel", pageWidth=str(CANVAS[0]), pageHeight=str(CANVAS[1]))
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    for n in range(count):
        x = 10 + 55 * n + (dx if n == 0 else 0)
        style = f"shape=rectangle;fillColor={colour};strokeColor=none;"
        if image and n == 1:
            style = "shape=image;image=crop(65,20,40,30);"
        cell = ET.SubElement(root, "mxCell", id=str(n + 2), parent="1", vertex="1", style=style)
        ET.SubElement(cell, "mxGeometry", x=str(x), y="20", width="40", height="30", **{"as": "geometry"})
    return ET.tostring(model, encoding="unicode")


def source_png():
    buf = BytesIO()
    Image.new("RGB", CANVAS, "#BD8730").save(buf, format="PNG")
    buf.seek(0)
    return buf


def measure(browser, xmls):
    from meanflow_layers import frame

    gold = adapter.compile_target(browser, xmls[0], frame(*CANVAS))
    return [
        adapter.evaluate(browser, gold, xml, CANVAS, source_png(), [1] * len(xml.encode()), 0) for xml in xmls
    ]


class CompilerTests(unittest.TestCase):
    def test_validation(self):
        xml = diagram()
        self.assertEqual(adapter.checked_native(xml, CANVAS)[2], "pass")
        self.assertEqual(adapter.checked_native(xml[:-1], CANVAS)[2], "ParseError")
        self.assertEqual(
            adapter.checked_native(xml.replace('x="10"', 'x="NaN"'), CANVAS)[2], "invalid_geometry"
        )
        self.assertEqual(
            adapter.checked_native(xml.replace("<mxGraphModel ", '<mxGraphModel background="?" '), CANVAS)[2],
            "invalid_background",
        )

    def test_crop(self):
        xml = diagram(image=True)
        result = crop.materialize(xml, source_png(), CANVAS)
        self.assertIn(b"data:image/png", result)
        self.assertNotIn(b"crop(", result)
        refused = xml.replace("crop(65,20,40,30)", "crop(0,0,180,110)")
        self.assertTrue(adapter.checked_native(refused, CANVAS)[2].startswith("crop_"))

    def test_scores(self):
        def box(name, x, size):
            return Item(
                name,
                name,
                "node",
                (x, 0, size, size),
                size**2,
                size**2,
                np.array([1.0, 2.0, 3.0]),
                "",
                {},
                "rectangle",
                intrinsic_size=(size, size),
            )

        a, b = box("a", 0, 20), box("b", 50, 10)
        good = score([a, b], [b, a])
        self.assertAlmostEqual(good["reward"], 1.0)
        self.assertAlmostEqual(good["rows"][0]["w"], 2.0 / 3.0)
        self.assertEqual(score([a, b], [a])["missing"], 1)
        self.assertLess(score([a, b], [b])["reward"], score([a, b], [a])["reward"])
        self.assertLess(score([a, b], [a, b, box("c", 80, 10)])["reward"], 1.0)
        with self.assertRaises(ValueError):
            score([a, b], [a, a])


class RenderTests(unittest.TestCase):
    def test_native_credit(self):
        from meanflow_d5_gold import runtime

        cases = [diagram(), diagram(dx=8), diagram(count=1), diagram(count=3), diagram(colour="#DD7620")]
        with runtime() as browser:
            results = measure(browser, cases)
        self.assertTrue(all(r["status"] == "pass" for r in results))
        self.assertAlmostEqual(results[0]["reward"], 1.0)
        self.assertTrue(all(r["reward"] < results[0]["reward"] for r in results[1:]))
        self.assertEqual(results[2]["missing"], 1)
        self.assertEqual(results[3]["extra"], 1)
        credits = adapter.group(results)
        self.assertAlmostEqual(sum(c["global_z"] for c in credits), 0.0)
        self.assertTrue(any(v["kind"] == "extra" and v["adv"] < 0 for v in credits[3]["cells"].values()))
        mixed = adapter.group([results[0], adapter.failure("ParseError")])
        self.assertFalse(mixed[1]["cells"])
        self.assertLess(mixed[1]["global_z"], 0.0)
        self.assertTrue(all(c["all_invalid"] for c in adapter.group([adapter.failure("length")] * 5)))


class ActorTests(unittest.TestCase):
    def test_loss_mask(self):
        import torch
        import meanflow_d5_online as online

        rec = dict(
            completion_tokens=6,
            forced_n=1,
            first_n=2,
            body_start=3,
            sampled_think=2,
            thought_excess=0,
            body_excess=0,
            length_scale=1.0,
            stop_reason="eos",
            d5_result=adapter.failure("ParseError"),
            d5_credit={"global_z": -1.0, "cells": {}, "all_invalid": False},
        )
        sample = dict(token_adv=torch.zeros(7), loss_mask=torch.tensor([1, 1, 0, 1, 1, 1, 1]))
        online.apply(sample, rec, 0.5)
        torch.testing.assert_close(
            sample["token_adv"], torch.tensor([-0.1, -0.1, 0.0, -0.5, -0.5, -0.5, -0.5])
        )
        sample["loss_mask"].fill_(1)
        with self.assertRaises(ValueError):
            online.apply(sample, rec, 0.5)


if __name__ == "__main__":
    unittest.main()
