import sys
import os
from PIL import Image, ImageDraw, ImageFont

def text_to_image(input_txt_path, output_png_path):
    # Read last 35 lines of the log file
    if not os.path.exists(input_txt_path):
        print(f"File not found: {input_txt_path}")
        return

    with open(input_txt_path, 'r') as f:
        lines = f.readlines()

    # Keep only the last 35 lines or so to fit nicely in a screenshot
    max_lines = 40
    if len(lines) > max_lines:
        lines = ["... [truncated for screenshot] ...\n"] + lines[-max_lines:]

    # Clean lines (remove carriage returns, clean up some whitespace)
    lines = [line.replace('\r', '').rstrip('\n') for line in lines]

    # Theme colors
    bg_color = (30, 30, 30)      # Dark grey terminal bg
    text_color = (220, 220, 220)  # Off-white
    title_bar_color = (45, 45, 45) # Darker header
    title_text_color = (150, 150, 150)
    border_color = (60, 60, 60)

    # Window buttons
    red_btn = (255, 95, 86)
    yellow_btn = (255, 189, 46)
    green_btn = (39, 201, 63)

    # Load font
    font = None
    font_size = 13
    font_paths = [
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Monaco.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Courier New.ttf"
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except Exception:
                continue

    if font is None:
        font = ImageFont.load_default()

    # Calculate sizes
    line_height = 18
    header_height = 40
    padding = 20
    
    # Estimate width and height
    max_line_len = max(len(l) for l in lines) if lines else 10
    char_width = 8 # rough estimate
    img_width = max(800, max_line_len * char_width + padding * 2)
    img_height = len(lines) * line_height + header_height + padding * 2

    # Create image
    img = Image.new('RGB', (img_width, img_height), bg_color)
    draw = ImageDraw.Draw(img)

    # Draw title bar background
    draw.rectangle([(0, 0), (img_width, header_height)], fill=title_bar_color)
    draw.line([(0, header_height), (img_width, header_height)], fill=border_color, width=1)

    # Draw window buttons
    btn_y = 20
    btn_r = 6
    draw.ellipse([(20 - btn_r, btn_y - btn_r), (20 + btn_r, btn_y + btn_r)], fill=red_btn)
    draw.ellipse([(40 - btn_r, btn_y - btn_r), (40 + btn_r, btn_y + btn_r)], fill=yellow_btn)
    draw.ellipse([(60 - btn_r, btn_y - btn_r), (60 + btn_r, btn_y + btn_r)], fill=green_btn)

    # Draw title text
    title_text = f"Terminal - {os.path.basename(input_txt_path)}"
    # Using load_default title drawing
    draw.text((100, 12), title_text, fill=title_text_color)

    # Draw body text
    y = header_height + padding
    for line in lines:
        draw.text((padding, y), line, fill=text_color, font=font)
        y += line_height

    # Save image
    os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
    img.save(output_png_path)
    print(f"Screenshot successfully saved to: {output_png_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python text_to_image.py <input_txt_path> <output_png_path>")
    else:
        text_to_image(sys.argv[1], sys.argv[2])
