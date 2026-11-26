# # src/utils.py
# import base64
# from io import BytesIO
# from PIL import Image
# import numpy as np
# from src.model import preprocess_image_pil

# def base64_to_pil(b64string):
#     if b64string.startswith('data:'):
#         b64string = b64string.split(',', 1)[1]
#     decoded = base64.b64decode(b64string)
#     return Image.open(BytesIO(decoded))

# def prepare_image_from_base64(b64string):
#     pil = base64_to_pil(b64string)
#     return preprocess_image_pil(pil)










# src/utils.py
import base64
from io import BytesIO
from PIL import Image
from src.model import preprocess_image_pil

def base64_to_pil(b64string):
    if b64string.startswith('data:'):
        b64string = b64string.split(',', 1)[1]
    decoded = base64.b64decode(b64string)
    return Image.open(BytesIO(decoded))

def prepare_image_from_base64(b64string):
    pil = base64_to_pil(b64string)
    return preprocess_image_pil(pil)

