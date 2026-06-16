import os
from PIL import Image

def resize_provided_icon(size):
    icon_path = "PnemoX_Icon.png"
    if not os.path.exists(icon_path):
        print(f"Error: {icon_path} not found in the current directory.")
        return
        
    img = Image.open(icon_path)
    
    # Standard PWA icons must be square. Let's resize it.
    resized_img = img.resize((size, size), Image.Resampling.LANCZOS)
    
    output_path = f"icon-{size}.png"
    resized_img.save(output_path)
    print(f"Generated {output_path} from {icon_path}")

if __name__ == "__main__":
    # Change directory to the script's directory (pwa/)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    resize_provided_icon(192)
    resize_provided_icon(512)
