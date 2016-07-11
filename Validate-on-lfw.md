## 1. Install dependencies
In the below description it is assumed that<br>
a) Tensorflow has been [installed](Running-training#1-install-tensorflow),<br>
b) the Facenet [repo](https://github.com/davidsandberg/facenet.git) has been [cloned](Running-training#2-clone-the-facenet-repo),<br>
c) Dlib has been [installed](Running-training#install-dlib) and<br>
d) the face landmarks has been [downloaded](Running-training#download-face-landmarks).

## 2. Download the LFW dataset
The LFW dataset can be found [here](http://vis-www.cs.umass.edu/lfw/). Following the [OpenFace](https://github.com/cmusatyalab/openface) alignment procedure the Deep Funneled images are used when Dlib fails to detect a face in an image.
#### 1. Download unaligned images from [here](http://vis-www.cs.umass.edu/lfw/lfw.tgz)
In this example the archive is downloaded to `~/Downloads`.
#### 2. Extract the unaligned images to local storage
Assuming you have a directory `~/datasets` for storing datasets
```
cd ~/datasets
tar xvf ~/Downloads/lfw.tgz
```

#### 3. Download the deep funneled images from [here](http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz)
In this example the archive is downloaded to `~/Downloads`.

#### 4. Extract the deep funneled images to local storage
Assuming you have a directory `~/datasets` for storing datasets
```
cd ~/datasets
tar xvf ~/Downloads/lfw-deepfunneled.tgz
```

## 3. Align the LFW dataset
Alignment of the LFW dataset can be done using `align_dataset`.

Alignment of the LFW dataset with fallback to the deep funneled images is done something like this:<br>
`python align_dataset.py --dlib_face_predictor ~/models/dlib/shape_predictor_68_face_landmarks.dat --input_dir ~/datasets/lfw/lfw --prealigned_dir ~/datasets/lfw/lfw-deepfunneled --output_dir ~/datasets/lfw/lfw_aligned_new_96_96 --image_size 96 --face_size 96 --use_new_alignment`

## 4. Download pre-trained model (optional)
If you don not have your own trained model that you would like to test and easy way forward is to download a pre-trained model to run the test on.
One such model can be found [here](https://drive.google.com/open?id=0B5MzpY9kBtDVRUJzYWhsS21tYzQ). Download and extract the model and place in your favorite models directory (in this example we use `~/models/facenet/`). After extracting the archive there should be a new folder `20160514-234418` with the contents<br>
```
model.ckpt-500000
model.ckpt-500000.meta
```

## 5. Download the LFW image pairs text file
A text file containing the positive and negative image pairs used for testing should be downloaded from [here]. It is assumed that this file is placed in the data directory, i.e. `.../facenet/data`. If this file is placed somewhere else it can be pointed to with the flag `--lfw_pairs` in the step below.

## 6. Run the test
The test is ran using `validate_on_lfw`:<br>
`python validate_on_lfw --model_file ~/models/facenet/20160514-234418/model.ckpt-500000 --lfw_dir ~/datasets/lfw/lfw_aligned_new_96_96`

This will <br>
a) load the model,<br>
b) load and parse the text file with the image pairs, <br>
c) calculate the embeddings for all the images in the test set,<br>
d) calculate the accuracy and validation rate (@FAR=-10e-3), and <br>
e) plot the Receiver Operating Characteristic (ROC) curve

A typical output from the the test looks like this:
```
...
Calculated embeddings for batch 199 of 200: time=0.087 seconds
Calculated embeddings for batch 200 of 200: time=0.088 seconds
Accuracy: 0.919+-0.008
Validation rate: 0.27840+-0.03951 @ FAR=0.00100
```
