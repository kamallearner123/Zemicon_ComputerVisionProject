# Working with Jetson Nano for Machine Learning

## 1. Introduction
The NVIDIA Jetson Nano is a small, powerful computer for embedded AI and computer vision projects. It supports running machine learning (ML) and deep learning (DL) algorithms using frameworks like TensorFlow and Keras.

## 2. Getting Started
- **Power Supply:** Use a 5V/4A power supply for best performance.
- **OS Installation:** Flash the latest Jetson Nano SD card image from NVIDIA’s official website.
- **Initial Setup:** Connect keyboard, mouse, display, and network. Complete the first boot setup.

## 3. System Preparation
- Update and upgrade the system:
  ```bash
  sudo apt update && sudo apt upgrade -y
  ```
- Install Python 3 and pip:
  ```bash
  sudo apt install python3-pip
  ```

## 4. Installing TensorFlow and Keras
- Jetson Nano requires special TensorFlow builds. Use NVIDIA’s pre-built wheels:
  ```bash
  sudo apt install python3-pip libhdf5-serial-dev hdf5-tools
  sudo pip3 install --upgrade pip
  sudo pip3 install numpy
  wget https://developer.download.nvidia.com/compute/redist/jp/v46/tensorflow/tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl
  sudo pip3 install tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl
  sudo pip3 install keras
  ```
- For other versions, check NVIDIA forums or Jetson Zoo for compatible wheels.

## 5. Verifying Installation
- Test TensorFlow and Keras:
  ```python
  import tensorflow as tf
  import keras
  print(tf.__version__)
  print(keras.__version__)
  ```

## 6. Running ML Algorithms
- Use Jupyter Notebooks or Python scripts to run ML models.
- Example: Image classification, object detection, etc.
- Leverage GPU acceleration by default on Jetson Nano.

## 7. Tips and Best Practices
- Use swap memory for large models: `sudo fallocate -l 4G /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile`
- Monitor system resources: `tegrastats`
- Prefer lightweight models (MobileNet, Tiny-YOLO, etc.) for real-time performance.

## 8. Useful Resources
- [NVIDIA Jetson Nano Developer Guide](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-devkit)
- [Jetson Zoo (pre-built ML/DL packages)](https://elinux.org/Jetson_Zoo)
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/agx-autonomous-machines/jetson-nano/76)

---
This guide helps you get started with ML on Jetson Nano using TensorFlow, Keras, and more. For advanced projects, explore NVIDIA’s DeepStream SDK and TensorRT for optimized inference.