from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import datetime

# Load YOLOv8 model
model = YOLO('yolov8n.pt')

# Run prediction
results = model.predict(source=r"C:\Users\Bestha\OneDrive\Pictures\Screenshots\Screenshot 2025-10-20 132753.png", conf=0.25)

# Get first result
result = results[0]
plot_img = result.plot()  # numpy array

# Convert to PIL image
img = Image.fromarray(plot_img)
draw = ImageDraw.Draw(img)

# Intern name and date
name = "👩‍💻 Intern: gayathri"
date = "📅 Date: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
text = f"{name}    {date}"

# Use default font or fallback
try:
    font = ImageFont.truetype("arial.ttf", 20)
except:
    font = ImageFont.load_default()

# Get bounding box for the text (recommended way)
bbox = draw.textbbox((0, 0), text, font=font)
text_width = bbox[2] - bbox[0]
text_height = bbox[3] - bbox[1]

# Draw white rectangle as background
draw.rectangle(((0, 0), (text_width + 10, text_height + 10)), fill="white")

# Draw text on top
draw.text((5, 5), text, fill="black", font=font)

# Save output
output_path = "output.png"
img.save(output_path)

# Show the result
img.show()

# Optional: display in notebook
try:
    from IPython.display import Image as IPyImage, display
    display(IPyImage(filename=output_path))
except:
    pass
