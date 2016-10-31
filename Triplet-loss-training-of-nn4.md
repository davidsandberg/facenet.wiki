# Triplet Loss training of NN4
This page describes how to train the NN4 model using triplet loss. The performance of the model train in this way is quite limited, mainly due to that
a) The NN4 model does not really converge. The loss on the training set is relatively large without any regularization and the filters looks very noisy.
b) The Dlib face landmark detector misses many of the difficult examples, for example images with partial occlusion and faces in profile.

To train a model with better performance, please refer to [Classifier training of Inception-ResNet-v1](Classifier-training-of-inception-resnet-v1.md). However, since the training of a model using triplet loss is still useful (for example for fine tuning of a classifier) this description is kept.

## 1. Install Tensorflow
The current version of this FaceNet implementation requires Tensorflow version r0.10. It can be installed using [pip](https://www.tensorflow.org/versions/r0.10/get_started/os_setup.html#pip-installation) or from [sources](https://www.tensorflow.org/versions/r0.10/get_started/os_setup.html#installing-from-sources).<br>
Since training of deep neural networks is extremely computationally intensive it is recommended to use a CUDA enabled GPU. The Tensorflow installation page has a detailed description of how to install CUDA as well.

## 2. Clone the FaceNet [repo](https://github.com/davidsandberg/facenet.git)
This is done using the command <br>
`git clone https://github.com/davidsandberg/facenet.git`

## 3. Prepare training dataset(s)
### Dataset structure
It is assumed that the training dataset is arranged as below, i.e. where each class is a sub-directory containing the training examples belonging to that class.

    Aaron_Eckhart
        Aaron_Eckhart_0001.jpg

    Aaron_Guiel
        Aaron_Guiel_0001.jpg

    Aaron_Patterson
        Aaron_Patterson_0001.jpg

    Aaron_Peirsol
        Aaron_Peirsol_0001.jpg
        Aaron_Peirsol_0002.jpg
        Aaron_Peirsol_0003.jpg
        Aaron_Peirsol_0004.jpg
        ...


### Install Dlib
[Dlib](http://dlib.net/) is used for face alignment and can be installed using the command `pip install dlib`
or compiled from source as described by the [Dlib repository](https://github.com/davisking/dlib).
### Download face landmarks
Download face landmarks from [here](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) and extract to local storage (.../facenet/data/ in this example).
### Run alignment
The face alignment that is implemented here is based on the [OpenFace](https://github.com/cmusatyalab/openface) project. The file `shape_predictor_68_face_landmarks.dat` is the file that was downloaded and decompressed in the previous step.
Alignment of the FaceScrub dataset would then be done something like this:<br>
`python align_dataset.py --dlib_face_predictor ../../data/shape_predictor_68_face_landmarks.dat --input_dir ~/datasets/facescrub/facescrub/ --output_dir ~/datasets/facescrub/facescrub_new_110_96 --image_size 110 --face_size 96 --use_new_alignment`

The parameter `face_size` gives the size of the bounding box of the face in the aligned images. For the larger models, e.g. the [inception_resnet_v1](https://github.com/davidsandberg/facenet/blob/master/facenet/src/models/inception_resnet_v1.py) model this should be set to 160 pixels. The parameter `image_size` gives the size of the aligned images. Setting this parameter to a larger value than `face_size` results in a margin around the face bounding box, and this is needed when random cropping is applied during training. However, if random cropping is disabled, the center crop will be used when feeding images to the model. <br>

The parameter `use_new_alignment` enables an alternative linear transformation to be used for alignment. This algorithm has been supplied by Dante Knowles in [this thread](https://groups.google.com/forum/?utm_medium=email&utm_source=footer#!msg/cmu-openface/aQuYBLcVKAo/ZBC5mLaLAQAJ) and removes some distortions that are produced with the baseline transformation. It is reported to significantly improve performance of the final model.

## 4. Start training
Training is started by running `facenet_train.py`. <br>
`python facenet_train.py --logs_base_dir ~/logs/facenet/ --models_base_dir ~/models/facenet --data_dir ~/datasets/facescrub/facescrub_new_110_96:~/datasets/casia/casia_new_110_96 --model_def models.nn4`

When training is started subdirectories for training session named after the data/time training was started on the format `yyyymmdd-hhmm` is created in the directories `log_base_dir` and `models_base_dir`. The parameter `data_dir` is used to point out the location of the training dataset. It should be noted that the union of several datasets can be used by separating the paths with a colon. Finally, the descriptor of the inference network is given by the `model_def` parameter. In the example above, `models.nn4` points to the `nn4` module in the package `models`. This module must define a function `inference(images, ...)`, where `images` is a placeholder for the input images (dimensions <?,96,96,3>) and returns a reference to the `embeddings` variable.

During training the model is evaluated once every 1000 batches. Evaluation is done both on the training set and the validation set. Which classes belongs to each set is selected when training is started and depends on the random seed which can be set by the parameter `seed`. The training will continue until the `max_nrof_epochs` is reached, which by default is set to 500 epochs. With a Nvidia GTX 980 GPU, Tensorflow r0.9, CuDNN 4 and the `nn4` model this takes roughly 72 hours.

## 5. Running TensorBoard
While FaceNet training is running it can be interesting to monitor the learning process. This can be done using [TensorBoard](https://www.tensorflow.org/versions/r0.9/how_tos/summaries_and_tensorboard/index.html#launching-tensorboard). To start TensorBoard, run the command <br>`tensorboard --logdir=~/logs/facenet --port 6006`<br> and then point your web browser to <br>http://localhost:6006/
