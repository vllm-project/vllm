def consistent_images(images,grid,patch):
    # Match the serving processor's uint8 tensor resize before normalization.
    if not images or grid is None:return images
    from PIL import Image
    if len(images)!=len(grid) or not all(isinstance(im,Image.Image) and im.mode=='RGB' for im in images):return images
    out=[];changed=False
    for image,(t,h,w) in zip(images,grid.tolist(),strict=True):
        size=(int(w)*patch,int(h)*patch)
        if image.size!=size:
            import torchvision.transforms.functional as TF
            image=TF.to_pil_image(TF.resize(TF.pil_to_tensor(image),[size[1],size[0]],interpolation=TF.InterpolationMode.BICUBIC,antialias=True))
            changed=True
        out.append(image)
    return out if changed else images

