<div align="center">
  
# Open-Vocabulary Affordance Detection in 3D Point Clouds
  
[![Conference](https://img.shields.io/badge/IROS-2023-FGD94D.svg)](https://ieee-iros.org/)
[![Paper](https://img.shields.io/badge/Paper-arxiv.2303.02401-FF6B6B.svg)](https://arxiv.org/abs/2303.02401)


Official code for the IROS 2023 paper "Open-Vocabulary Affordance Detection in 3D Point Clouds".

<h2><a href="https://ieee-iros.org/iros-2023-award-winners/">Best Overall and Best Student Paper Awards Finalist</a></h2>


<img src="./demo/intro.gif" width="700">

We present OpenAD for a new task of open-vocabulary affordance detection in 3D point clouds. Different from traditional methods that are restricted to a predefined affordance labels set, OpenAD can detect unlimited affordances conveyed through the form of natural language.

![image](demo/method.jpg)
Our key idea is to learn collaboratively the mapping between the language labels and the visual features of the point cloud.

</div>

## 1. Getting Started
We strongly encourage you to create a separate conda environment.

    conda create -n openad python=3.12
    conda activate openad
    conda install pip
    pip install -r requirements.txt

The pinned PyTorch build targets CUDA 12.8; see the comment in ```requirements.txt``` to use another version.

## 2. Data
Download the data from [this drive folder](https://drive.google.com/drive/folders/1f-_V_iA6POMYlBe2byuplJfdKmV72BHu?usp=sharing) and place the files in a ```data/``` folder at the root of this repository.

## 3. Training
We support 2 backbones, [PointNet++](https://proceedings.neurips.cc/paper/2017/file/d8bf84be3800d12f74d8b05e9b89836f-Paper.pdf) and [DGCNN](https://dl.acm.org/doi/pdf/10.1145/3326362), and 2 settings, full-shape and partial-view. There is one configuration file for each combination:

| Backbone | Full-shape | Partial-view |
|---|---|---|
| PointNet++ | ```config/openad_pn2/full_shape_cfg.py``` | ```config/openad_pn2/partial_view_cfg.py``` |
| DGCNN | ```config/openad_dgcnn/full_shape_cfg.py``` | ```config/openad_dgcnn/partial_view_cfg.py``` |

Run the following command to start training on GPU 0:

    CUDA_VISIBLE_DEVICES=0 python3 train.py --config ./config/openad_pn2/full_shape_cfg.py

The CLIP text encoder is frozen, and it is downloaded automatically at the first use. These files are saved to ```work_dir```, which can be changed in the configuration or with ```--work_dir```:

* ```run.log```: the training log.
* ```best_model.t7```: the model with the best mIoU on the validation data.
* ```current_model.t7```: the model after the latest epoch.

## 4. Open-Vocabulary Testing
Execute the following command to test a trained model, on the affordance texts of the training and on new texts:

    CUDA_VISIBLE_DEVICES=0 python3 test_open_vocab.py --config <your configuration file> --checkpoint <your trained model checkpoint>

To test other texts, change ```open_vocab_affordance``` in ```config/base.py```.

Performance can differ between runs, in both training and testing: some affordances may be detected better and others worse.

We provide the pretrained models with the PointNet++ backbone at [this drive](https://drive.google.com/drive/folders/17895vwgGHfIlDj3q0a7BOg6cotH5RTjm?usp=sharing): ```best_model_openad_pn2_estimation.t7``` for the full-shape setting and ```best_model_openad_pn2_partial.t7``` for the partial-view setting.

## 5. Visualization
Example results of the PointNet++ model in the full-shape setting, on objects not seen in training:

<img src="./demo/visualization.png" width="700">

## 6. Interactive 3D Viewer
<div align="center">
<img src="./demo/viewer.gif" width="800">

OpenAD does not fix the label of a point, but finds the most suitable one in the given label set.

<img src="./demo/open_vocab.gif" width="800">

Example results for new affordance texts.
</div>

We provide interactive 3D visualizations of example results, on objects not seen in training. Download the files and open them in a browser. In both, you can choose any subset of the affordances of an object, and the points are labeled again:

* [```docs/viewer.html```](./docs/viewer.html): detected affordances next to the ground truth.
* [```docs/open_vocab.html```](./docs/open_vocab.html): results for new texts that are not in the training data, e.g. "slice" instead of "cut".

Results vary across objects and texts.

## 7. Citation

If you find our work useful for your research, please cite:
```
@inproceedings{Nguyen2023open,
      title={Open-vocabulary affordance detection in 3d point clouds},
      author={Nguyen, Toan and Vu, Minh Nhat and Vuong, An and Nguyen, Dzung and Vo, Thieu and Le, Ngan and Nguyen, Anh},
      booktitle = IROS,
      year      = 2023
}
```

## 8. Acknowledgement

Our source code is built with the heavy support from [3D AffordaceNet](https://github.com/Gorilla-Lab-SCUT/AffordanceNet). We express a huge thank to them.
