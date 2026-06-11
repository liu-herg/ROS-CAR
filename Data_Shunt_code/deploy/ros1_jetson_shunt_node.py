#!/usr/bin/env python3
import json
from pathlib import Path
import sys

import cv2
from cv_bridge import CvBridge
import rospy
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import String


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from deploy.jetson_inference_shunt import JetsonDataShuntInfer


class JetsonDataShuntNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.frame_skip = rospy.get_param("~frame_skip", 0)
        self.top_k = rospy.get_param("~top_k", 5)
        self.frame_count = 0
        self.busy = False

        class_labels = rospy.get_param("~class_labels", "")
        classes = None
        if class_labels:
            classes = [item.strip() for item in class_labels.split(",") if item.strip()]

        self.infer = JetsonDataShuntInfer(
            model_path=rospy.get_param(
                "~model1_path",
                "/home/nvidia/data-shunt/models/yolov8n_fp16.engine",
            ),
            model2_path=rospy.get_param(
                "~model2_path",
                "/home/nvidia/data-shunt/models/yolov8n_2_fp16.engine",
            ),
            threshold=rospy.get_param("~threshold", 0.50),
            stage2_threshold=rospy.get_param("~stage2_threshold", None),
            candidate_threshold=rospy.get_param("~candidate_threshold", 0.001),
            top_k=self.top_k,
            cloud_url=rospy.get_param("~cloud_url", "") or None,
            cloud_timeout=rospy.get_param("~cloud_timeout", 10.0),
            class_labels=classes,
        )

        image_topic = rospy.get_param("~image_topic", "/camera/image_raw")
        result_topic = rospy.get_param("~result_topic", "/data_shunt/result")

        self.pub = rospy.Publisher(result_topic, String, queue_size=10)
        self.sub = rospy.Subscriber(
            image_topic, RosImage, self.image_callback, queue_size=1, buff_size=2**24
        )
        rospy.loginfo("Jetson Data-Shunt node subscribed to %s", image_topic)
        rospy.loginfo("Jetson Data-Shunt results publishing to %s", result_topic)
        rospy.loginfo(
            "Jetson Data-Shunt YOLO stage1 model: %s",
            self.infer.model_path,
        )
        rospy.loginfo("Jetson Data-Shunt YOLO stage2 model: %s", self.infer.model2_path)

    def image_callback(self, msg):
        if self.busy:
            return
        self.frame_count += 1
        if self.frame_skip and (self.frame_count % (self.frame_skip + 1) != 0):
            return

        self.busy = True
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            result = self.infer.predict_cv2(cv_image, top_k=self.top_k)
            result["stamp"] = msg.header.stamp.to_sec()
            result["frame_id"] = msg.header.frame_id
            self.pub.publish(json.dumps(result, ensure_ascii=False))
        except Exception as exc:
            rospy.logerr("Jetson Data-Shunt inference failed: %s", exc)
        finally:
            self.busy = False


def main():
    rospy.init_node("jetson_data_shunt_node")
    JetsonDataShuntNode()
    rospy.spin()


if __name__ == "__main__":
    main()
