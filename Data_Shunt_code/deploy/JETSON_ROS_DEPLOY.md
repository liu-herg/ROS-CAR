# Jetson Nano ROS 部署 Data-Shunt

cd /home/cso/data-shunt/deploy
chmod +x run_jetson_data_shunt.sh
./run_jetson_data_shunt.sh once





本目录把原始 Data-Shunt 论文代码封装成 ROS1 图像识别节点。它不是 SLAM 或导航节点，而是订阅相机图像，先在小车端用小模型推理，低置信度时再把图像发给云端 CLIP 大模型，并发布分类结果。

## 1. 推荐运行方式

- Jetson Nano：JetPack 4.6.x 更常见，对应 Ubuntu 18.04。
- ROS：Melodic 常见；如果你的镜像是 Ubuntu 20.04，则通常是 ROS Noetic。
- 输入：RGB 相机话题，例如 `/camera/image_raw`。
- 输出：`/data_shunt/result`，消息类型为 `std_msgs/String`，内容是 JSON。
- 推荐架构：Jetson Nano 只跑小模型；云端 GPU/服务器跑大模型。

## 2. 拷贝项目到小车

在电脑端执行，按你的 Jetson 用户名和 IP 修改：

```bash
scp -r Data-Shunt jetson@192.168.1.100:/home/jetson/
```

也可以用 U 盘直接复制到：

```bash
/home/jetson/Data-Shunt
```

## 3. 安装系统依赖

```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv ros-melodic-cv-bridge ros-melodic-sensor-msgs ros-melodic-std-msgs
```

如果是 ROS Noetic，把命令中的 `melodic` 改为 `noetic`。

## 4. 安装 PyTorch 与 TorchVision

Jetson Nano 不建议直接安装 PyPI 上的通用 `torch` 包。请安装与当前 JetPack 匹配的 NVIDIA Jetson 版本 PyTorch 和 TorchVision。

安装后先验证：

```bash
python3 - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

如果第二行是 `True`，说明 CUDA 侧可用。

## 5. 安装小车端 Python 依赖

```bash
cd /home/jetson/Data-Shunt/Data_Shunt_code
python3 -m pip install -r deploy/requirements-common.txt
```

如果小车端使用云端大模型，不需要在 Jetson Nano 上安装 CLIP。

## 6. 云端启动大模型服务

在云服务器或一台有 GPU 的电脑上放一份 `Data-Shunt` 代码，然后安装依赖：

```bash
cd /path/to/Data-Shunt/Data_Shunt_code
python3 -m pip install -r deploy/requirements-cloud.txt
python3 -m pip install git+https://github.com/openai/CLIP.git
```

启动云端 CLIP 服务：

```bash
cd /path/to/Data-Shunt/Data_Shunt_code
python3 deploy/cloud_clip_server.py
```

默认监听：

```text
http://0.0.0.0:8000/predict
```

在小车上测试能否访问云端：

```bash
curl http://云服务器IP:8000/health
```

如果访问失败，检查小车和云服务器是否在同一网络、服务器防火墙是否放行 `8000` 端口。

## 7. 创建 ROS 包

```bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws/src
catkin_create_pkg data_shunt_ros rospy sensor_msgs std_msgs cv_bridge
mkdir -p data_shunt_ros/scripts data_shunt_ros/launch
cp /home/jetson/Data-Shunt/Data_Shunt_code/deploy/ros1_data_shunt_node.py data_shunt_ros/scripts/
cp /home/jetson/Data-Shunt/Data_Shunt_code/deploy/data_shunt_ros1.launch data_shunt_ros/launch/
chmod +x data_shunt_ros/scripts/ros1_data_shunt_node.py
cd ~/catkin_ws
catkin_make
```

把 Data-Shunt 代码路径加入环境变量：

```bash
echo 'export PYTHONPATH=/home/jetson/Data-Shunt/Data_Shunt_code:$PYTHONPATH' >> ~/.bashrc
source ~/.bashrc
```

## 8. 启动节点

先确认相机话题：

```bash
rostopic list | grep image
```

### 先跑通端云链路

如果当前只想验证小车、ROS、相机、云端服务能连通，可以先不加载小模型，直接强制请求云端：

```bash
source ~/catkin_ws/devel/setup.bash
roslaunch data_shunt_ros data_shunt_ros1.launch \
  image_topic:=/camera/image_raw \
  frame_skip:=2 \
  force_cloud:=true \
  cloud_large_url:=http://云服务器IP:8000/predict \
  class_labels:=bottle,chair,person,door,table,wall,floor
```

这个模式下：

- Jetson Nano 不加载 `Small_model.pth`
- 类别不限制为 CIFAR100
- 每次处理图像时直接请求云端大模型
- 适合先确认链路能跑通

启动：

```bash
source ~/catkin_ws/devel/setup.bash
roslaunch data_shunt_ros data_shunt_ros1.launch image_topic:=/camera/image_raw frame_skip:=2
```

端云协同时启动：

```bash
source ~/catkin_ws/devel/setup.bash
roslaunch data_shunt_ros data_shunt_ros1.launch \
  image_topic:=/camera/image_raw \
  frame_skip:=2 \
  cloud_large_url:=http://云服务器IP:8000/predict
```

查看输出：

```bash
rostopic echo /data_shunt/result
```

输出示例：

```json
{
  "used_large_model": true,
  "large_model_location": "cloud",
  "latency_ms": 85.231,
  "predictions": [
    {"label": "bottle", "class_id": 9, "probability": 0.81}
  ],
  "stamp": 1780800000.0,
  "frame_id": "camera"
}
```

## 9. 性能建议

- `frame_skip:=2` 表示每 3 帧推理 1 帧，适合 Jetson Nano 起步测试。
- 如果延迟太高，可以先把 `confidence_threshold` 调低，例如 `0.95`，减少云端调用次数。
- 如果网络不稳定，建议先用小模型跑通链路，再启用云端大模型。
- 原始权重是 CIFAR100 分类模型，不是专门针对小车场景训练的模型；要识别道路、障碍物、交通标识或实验室目标，需要用你的任务数据重新训练或微调。

## 10. 和导航系统集成

这个节点只发布感知结果，不直接控制底盘。后续可以再写一个策略节点：

- 订阅 `/data_shunt/result`
- 订阅雷达或导航状态
- 根据识别结果发布 `/cmd_vel` 或导航目标

建议先只做识别结果显示，确认延迟和准确率，再接入运动控制。
