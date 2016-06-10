Performance optimization
========================

On this page the results from a performance optimization campaign are described.
The combination of [FaceScrub](http://vintage.winklerbros.net/facescrub.html) dataset  and the [CASIA-WebFace](http://www.cbsr.ia.ac.cn/english/CASIA-WebFace-Database.html) dataset has been used to train the models.
The data has been pre-processed as described on the [OpenFace](https://cmusatyalab.github.io/openface/models-and-accuracies/) web page, i.e. using

`./util/align-dlib.py dataset/facescrub/raw align outerEyesAndNose dataset/facescrub/fs_aligned_96 --size 96`

This requires cloning of the [OpenFace repository](https://github.com/cmusatyalab/openface) as well. An alternative implementation that does pretty much the same thing is included in this repository as well (see below), but this has not been used for the alignment used for these experiments.

`python align_dataset.py --input_dir ~/datasets/facescrub/raw --output_dir ~/datasets/facescrub/fs_aligned_96 --image_size 96 --face_size 96`

The models are trained for 500 epochs with a batch size of 90 images. The performance would likely increase a slight bit with some more training, but with this dataset 500 epochs should be enough to make a fair comparison between the model alternatives. Except for the parameter settings given below the defaults in this implementation has been used.

## Alternatives

* Baseline
 - The FaceNet implementation with default settings is used. Batch Normalization is used after each convolutional layer. AdaGrad with learning rate 0.1 is used for optimization.
 - Model: [20160514](https://drive.google.com/file/d/0B5MzpY9kBtDVb3F4OHE4QW04eHM/view?usp=sharing)
* AdaDelta optimizer (Torch defaults: rho=0.9, epsilon=1e-6)
  - The OpenFace implementation uses an AdaDelta optimizer, but this was not available in the first releases of Tensorflow. Here the parameter values (rho and epsilon) has been set to the Torch defaults.
  - Model: [20160517](https://drive.google.com/file/d/0B5MzpY9kBtDVOGFxZTdUdVNRUFU/view?usp=sharing)
* Dropout (--keep_probability 0.5)
   - Dropout with keep probability equal to 0.5 is used in the fully connected layer.
   - Model: [20160520](https://drive.google.com/file/d/0B5MzpY9kBtDVS0h6UkdLbENSNk0/view?usp=sharing)
* L2 pooling (--pool_type L2)
 - L2 pooling is used instead of Max pooling for layers 3b, 4a, 4b, 4c, 4d and 5a since that's what was used in the FaceNet paper.
 - Model: [20160523](https://drive.google.com/file/d/0B5MzpY9kBtDVd2VDdFR2R2R2TFE/view?usp=sharing)
* Local Response Normalization (--lrn True)
 - Local Response Normalization (LRN) is used after the first  and before the second max pooling layer as described in the FaceNet paper.
 - Model: [20160526](https://drive.google.com/file/d/0B5MzpY9kBtDVbTZRSlVyVENXbU0/view?usp=sharing)
* *AdaDelta optimizer (Tensorflow defaults: rho=0.95, epsilon=1e-8)*
 - Not done yet


## Results

After each epoch the accuracy for both the training and validation dataset is evaluated. The instantaneous (unfiltered) parameters are used for this evaluation. Below these learning curves are shown. The accuracies that are presented in the legends are calculated as the average accuracy over the last 100 epochs.

![alt text](Performance-optimization/trainingAcc.png "Training Accuracy")
![alt text](Performance-optimization/validationAcc.png "Training Accuracy")
