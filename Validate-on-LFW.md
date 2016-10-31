## 1. Install dependencies
In the below description it is assumed that<br>
a) Tensorflow has been [installed](Running-training#1-install-tensorflow), and<br>
b) the Facenet [repo](https://github.com/davidsandberg/facenet.git) has been [cloned](Running-training#2-clone-the-facenet-repo)<br>

## 2. Download the LFW dataset
#### 1. Download unaligned images from [here](http://vis-www.cs.umass.edu/lfw/lfw.tgz)
In this example the archive is downloaded to `~/Downloads`.
#### 2. Extract the unaligned images to local storage
Assuming you have a directory `~/datasets` for storing datasets
```
cd ~/datasets
tar xvf ~/Downloads/lfw.tgz
```

## 3. Align the LFW dataset
Alignment of the LFW dataset can be done using `align_dataset_mtcnn` in the `align` module.

Alignment of the LFW dataset is done something like this:<br>
`for N in {1..4}; do python align_dataset_mtcnn.py ~/datasets/lfw/raw  ~/datasets/lfw/lfw_mtcnnpy_160 --image_size 160 --margin 32 --random_order --gpu_memory_fraction 0.25 & done`

The parameter `margin` controls how much wider aligned image should be cropped compared to the bounding box given by the face detector. 32 pixels with an image size of 160 pixels corresponds to a margin of 44 pixels with an image size of 182, which is the image size that has been used for training of the model below.

## 4. Download pre-trained model (optional)
If you don not have your own trained model that you would like to test and easy way forward is to download a pre-trained model to run the test on.
One such model can be found [here](https://drive.google.com/file/d/0B5MzpY9kBtDVVlBrcHppdTJQYTQ/view?usp=sharing). Download and extract the model and place in your favorite models directory (in this example we use `~/models/facenet/`). After extracting the archive there should be a new folder `20161030-023650` with the contents<br>
```
model-20161030-023650.ckpt-80000
model-20161030-023650.meta
```

## 5. Run the test
The test is ran using `validate_on_lfw`:<br>
`python validate_on_lfw ~/datasets/lfw/lfw_mtcnnpy_160 ~/models/facenet/20161030-023650`

This will <br>
a) load the model,<br>
b) load and parse the text file with the image pairs, <br>
c) calculate the embeddings for all the images in the test set,<br>
d) calculate the accuracy and validation rate (@FAR=-10e-3), and <br>
e) plot the Receiver Operating Characteristic (ROC) curve

A typical output from the the test looks like this:
```
Model directory: ~/models/facenet/20161030-023650
Metagraph file: model-20161030-023650.meta
Checkpoint file: model-20161030-023650.ckpt-80000
Runnning forward pass on LFW images
Accuracy: 0.978+-0.008
Validation rate: 0.92125+-0.01907 @ FAR=0.00099
```
