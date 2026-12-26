import io
import unittest

from PIL import Image, ImageDraw, ImageFont

from backend.ocr import extract_image_text


class OCRTests(unittest.TestCase):
    def test_extracts_a_visible_alarm_code_from_a_photo(self) -> None:
        image = Image.new("RGB", (1100, 220), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 100)
        draw.text((40, 35), "AL-01 ORANGE", fill="black", font=font)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        text = extract_image_text(buffer.getvalue())

        self.assertIn("AL-01", text)
        self.assertIn("ORANGE", text)


if __name__ == "__main__":
    unittest.main()
