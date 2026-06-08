#!/usr/bin/env python3
import json
from pathlib import Path
import sys

import cv2
from cv_bridge import CvBridge
from PIL import Image
import rospy
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import String


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from deploy.data_shunt_infer import DataShuntInfer


class DataShuntNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.frame_skip = rospy.get_param("~frame_skip", 0)
        self.top_k = rospy.get_param("~top_k", 5)
        self.frame_count = 0
        self.busy = False

        device = rospy.get_param("~device", "")
        threshold = rospy.get_param("~confidence_threshold", 0.99999)
        suppress_first_n = rospy.get_param("~suppress_first_n", 10)
        clip_model_name = rospy.get_param("~clip_model_name", "ViT-B/32")
        cloud_large_url = rospy.get_param("~cloud_large_url", "")
        cloud_timeout = rospy.get_param("~cloud_timeout", 10.0)
        force_cloud = rospy.get_param("~force_cloud", False)
        class_labels = rospy.get_param("~class_labels", "")
        classes = None
        if class_labels:
            classes = [item.strip() for item in class_labels.split(",") if item.strip()]

        self.infer = DataShuntInfer(
            confidence_threshold=threshold,
            clip_model_name=clip_model_name,
            device=device or None,
            suppress_first_n=suppress_first_n,
            cloud_large_url=cloud_large_url or None,
            cloud_timeout=cloud_timeout,
            classes=classes,
            force_cloud=force_cloud,
        )

        image_topic = rospy.get_param("~image_topic", "/camera/image_raw")
        result_topic = rospy.get_param("~result_topic", "/data_shunt/result")

        self.pub = rospy.Publisher(result_topic, String, queue_size=10)
        self.sub = rospy.Subscriber(
            image_topic, RosImage, self.image_callback, queue_size=1, buff_size=2**24
        )
        rospy.loginfo("Data-Shunt node subscribed to %s", image_topic)
        rospy.loginfo("Data-Shunt results publishing to %s", result_topic)
        if cloud_large_url:
            rospy.loginfo("Data-Shunt large model endpoint: %s", cloud_large_url)
        if force_cloud:
            rospy.loginfo("Data-Shunt force_cloud mode enabled; local small models are bypassed")

    def image_callback(self, msg):
        if self.busy:
            return
        self.frame_count += 1
        if self.frame_skip and (self.frame_count % (self.frame_skip + 1) != 0):
            return

        self.busy = True
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            result = self.infer.predict_pil(pil_image, top_k=self.top_k)
            result["stamp"] = msg.header.stamp.to_sec()
            result["frame_id"] = msg.header.frame_id
            self.pub.publish(json.dumps(result, ensure_ascii=False))
        except Exception as exc:
            rospy.logerr("Data-Shunt inference failed: %s", exc)
        finally:
            self.busy = False


def main():
    rospy.init_node("data_shunt_node")
    DataShuntNode()
    rospy.spin()


if __name__ == "__main__":
    main()
