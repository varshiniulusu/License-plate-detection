"""Generate fictional fixtures with known text for repeatable functional tests."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).parent
FONT = ImageFont.truetype("arialbd.ttf", 36)
def scene(number):
    im = Image.new("RGB",(640,320),"#747d88")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((35,22,605,298),radius=46,fill="#344354")
    d.polygon([(104,110),(152,36),(486,36),(539,110)],fill="#99afbc")
    d.rounded_rectangle((58,136,150,163),10,fill="#e43037")
    d.rounded_rectangle((490,136,582,163),10,fill="#e43037")
    d.rounded_rectangle((174,177,466,238),5,fill="#eef0eb",outline="#141414",width=3)
    d.text((320,207),number,font=FONT,anchor="mm",fill="#151515")
    return im

if __name__ == "__main__":
    clear = scene("AP39AB1234")
    scenes = dict(clear=clear, blurred=clear.filter(ImageFilter.GaussianBlur(2)),
                  night=ImageEnhance.Brightness(clear).enhance(.25),
                  tilted=clear.rotate(9,resample=Image.Resampling.BICUBIC),
                  low_resolution=clear.resize((200,100)), no_plate=Image.new("RGB",clear.size,"#82868a"))
    pair = Image.new("RGB",(1280,320))
    pair.paste(clear)
    pair.paste(scene("22BH1234AA"),(640,0))
    scenes["multiple_vehicles"] = pair
    for name,image in scenes.items():
        image.save(ROOT/(name+".png"))
    folder = ROOT/"crops"
    folder.mkdir(exist_ok=True)
    with (folder/"truth.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image","number"])
        for i,number in enumerate(["AP39AB1234","TS09CD5678","KA01MN4321","22BH1234AA"]):
            path = folder/f"plate{i}.png"
            scene(number).crop((174,177,467,239)).save(path)
            writer.writerow([path.name,number])

