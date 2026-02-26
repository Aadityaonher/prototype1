import os, mediapipe
root=os.path.dirname(mediapipe.__file__)
vision_dir=os.path.join(root,'tasks','python','vision')
for dirpath, dirnames, filenames in os.walk(vision_dir):
    print(dirpath, filenames)
