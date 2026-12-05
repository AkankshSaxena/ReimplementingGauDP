
#!/usr/bin/env python3
# The MASt3R Gradio demo, modified for predicting 3D Gaussian Splats for ECE 494

# --- Original License ---
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

import functools
import os
import sys
import tempfile

import gradio
import torch
from huggingface_hub import hf_hub_download

sys.path.append('src/mast3r_src')
sys.path.append('src/mast3r_src/dust3r')
sys.path.append('src/pixelsplat_src')
from dust3r.utils.image import load_images
from mast3r.utils.misc import hash_md5
import main
import utils.export as export

import src.pixelsplat_src.decoder_splatting_cuda as pixelsplat_decoder


def get_reconstructed_scene(outdir, model, device, silent, image_size, ios_mode, filelist):

    assert len(filelist) == 1 or len(filelist) == 2, "Please provide one or two images"
    if ios_mode:
        filelist = [f[0] for f in filelist]
    if len(filelist) == 1:
        filelist = [filelist[0], filelist[0]]
    imgs = load_images(filelist, size=image_size, verbose=not silent)

    for img in imgs:
        img['img'] = img['img'].to(device)
        img['original_img'] = img['original_img'].to(device)
        img['true_shape'] = torch.from_numpy(img['true_shape'])

    output = model(imgs[0], imgs[1])

    pred1, pred2 = output
    plyfile = os.path.join(outdir, 'gaussians.ply')
    export.save_as_ply(pred1, pred2, plyfile)

    return plyfile

if __name__ == '__main__':

    image_size = 512
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_name = "brandonsmart/splatt3r_v1.0"
    filename = "epoch=19-step=1200.ckpt"
    weights_path = hf_hub_download(repo_id=model_name, filename=filename)
    model = main.MAST3RGaussians.load_from_checkpoint(weights_path, device)
    model.eval()
    chkpt_tag = hash_md5(weights_path)
    outdir = "outputs/scene_pair"


    os.makedirs(outdir, exist_ok=True)
    filelist = [
        "/mnt/c/Users/tfigu/OneDrive/Documents/UIUC/ECE 494/finalproject/resized_512/20261201_134447.png",
        "/mnt/c/Users/tfigu/OneDrive/Documents/UIUC/ECE 494/finalproject/resized_512/20261201_134453.png",
    ]

    with torch.no_grad():
        ply_file = get_reconstructed_scene(
            outdir=outdir,
            model=model,
            device=device,
            silent=False,
            image_size=image_size,
            ios_mode=False,
            filelist=filelist,
        )

    
    print(f"Saved PLY to: {ply_file}")
    

