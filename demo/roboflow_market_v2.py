"""
Roboflow 导出 supermarket 数据集 v2（本地目录 data.v2i.yolov8），与 app 里语音/逻辑对齐.
来源元数据见 data.v2i.yolov8/README.roboflow.txt（CC BY 4.0）.
"""
from __future__ import annotations

# 与 data_local.yaml 中 names 顺序、拼写一致（Ultralytics 返回的标签与此一致）
SUPERMARKET_V2_CLASS_NAMES: tuple[str, ...] = (
    "AD_milk",
    "blue_box",
    "coca_cola_can",
    "dongpeng",
    "fanta_can",
    "green_box",
    "jingdian_milk",
    "lays_crisps",
    "liziyuan_milk",
    "mengniu_milk",
    "pepsi_cola_can",
    "red_box",
    "redbull_can",
    "shuyuan_crisps",
    "sprite_can",
    "telunsu_milk",
    "wanglaoji_can",
    "wangzai_milk_can",
    "yangleduo_milk",
    "yellow_box",
    "yili_milk",
)

SUPERMARKET_V2_CLASSES_LOWER: frozenset[str] = frozenset(x.lower() for x in SUPERMARKET_V2_CLASS_NAMES)

# 映射到语音里已有的「可乐/芬达/雪碧」通道（其余类别保留原名）
ROBOFLOW_CAN_TO_VOICE: dict[str, str] = {
    "coca_cola_can": "coke",
    "pepsi_cola_can": "coke",
    "fanta_can": "fanta",
    "sprite_can": "sprite",
}

# 播报用中文（可按需扩充）
ROBOFLOW_FRIENDLY_ZH: dict[str, str] = {
    "ad_milk": "AD钙奶",
    "blue_box": "蓝盒商品",
    "coca_cola_can": "可口可乐",
    "pepsi_cola_can": "百事可乐",
    "dongpeng": "东鹏特饮",
    "fanta_can": "芬达",
    "green_box": "绿盒商品",
    "jingdian_milk": "经典牛奶",
    "lays_crisps": "乐事薯片",
    "liziyuan_milk": "李子园",
    "mengniu_milk": "蒙牛牛奶",
    "red_box": "红盒商品",
    "redbull_can": "红牛",
    "shuyuan_crisps": "薯愿薯片",
    "sprite_can": "雪碧",
    "telunsu_milk": "特仑苏",
    "wanglaoji_can": "王老吉",
    "wangzai_milk_can": "旺仔牛奶",
    "yangleduo_milk": "养乐多",
    "yellow_box": "黄盒商品",
    "yili_milk": "伊利牛奶",
}
