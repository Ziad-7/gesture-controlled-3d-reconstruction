"""Run with the project's venv from the project root. All intermediate data stays here."""
from pathlib import Path
import sys
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base.parent))
from reconstruction.r1.pipeline import load_images,load_masks,preprocess_images,resize_masks,save_image_info,run_method
from reconstruction.r2.run import run
import yaml,cv2
cfg=yaml.safe_load(Path("config.yaml").read_text())
work=base/"work"
target=work/'r1/scan24'
target.mkdir(parents=True,exist_ok=True)
if not (target/'SIFT/matches/34_35.npz').exists():
    imgs,names=load_images("data/dtu/scan24/image",36)
    resized,gray,scales=preprocess_images(imgs,cfg)
    masks=resize_masks(load_masks("data/dtu/scan24/mask",names),resized)
    save_image_info(names,imgs,resized,scales,target,True)
    print(names,flush=True)
    run_method(gray,names,"SIFT",cfg,target,masks)
print(run("scan24",results=work,handoff=work/'sparse',progress=print))
