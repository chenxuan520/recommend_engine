#!/usr/bin/env python3
"""Prepare v2 expanded Chinese-centric multimodal dataset on Colab.

Merges 5 open Hugging Face datasets without downloading bulky audio externally:
1. joyfuljune/S16k (base 169k songs with 30s mel + vggish + playlists + 74 tags)
2. Genius-Society/emo163 (extra NetEase playlist co-occurrences + 12 emotion tags)
3. Xiaojy061212/LIN3046-Chinese-Lyrics-Dataset (102k Mandarin lyrics & classics)
4. jaxliu/Spotify_Million_Playlist_Dataset_Challenge (100k Spotify playlists)
   + LeData/media-metadata-deezer-playlists (16.7k Deezer playlists)
5. GildasLeDrogoff/spotify-huge-track-analysis-dataset (56M tracks + 12D acoustics)
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoTokenizer

try:
    import orjson
except ImportError:
    orjson = None

try:
    from opencc import OpenCC
    _T2S = OpenCC("t2s")
except Exception:
    _T2S = None


# -------------------- Constants & Regexes --------------------

HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
KANA_HANGUL_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af\u3130-\u318f]|々")
PAREN_SUFFIX_RE = re.compile(r"(?:\s*[\(（\[【][^\)）\]】]{1,48}[\)）\]】])+\s*$")
FEAT_SUFFIX_RE = re.compile(r"\s*[\(（]?\s*(?:feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
DASH_SUFFIX_RE = re.compile(
    r"\s*[-—]\s*(?:live|remaster(?:ed)?|acoustic|instrumental|ver\.?|version|demo|原唱|现场|伴奏).*$",
    re.IGNORECASE,
)
MULTI_SPACE_RE = re.compile(r"\s+")
LRC_TIMESTAMP_RE = re.compile(r"\[[^\]]{1,24}\]")
LYRIC_META_LINE_RE = re.compile(
    r"^(?:作词|作曲|编曲|制作人|混音|母带|录音|配唱|和声|吉他|贝斯|鼓|弦乐|监制|出品|统筹|"
    r"词|曲|唱|演唱|原唱|翻唱|后期|op|sp|lyricist|composer|arranger|producer)\s*[:：]?",
    re.IGNORECASE,
)
PURE_INSTRUMENTAL_LYRIC_RE = re.compile(r"纯音乐.*请.*欣赏|没有填词")

# Reject junk / fanfic / sped-up / karaoke / cover versions from candidate pools
JUNK_NAME_RE = re.compile(
    r"(?:"
    r"type\s*beat|"
    r"(?:^|\s|[\[【(\"“])free(?:[\]】)\"”]|\s+beat)|"
    r"(?:0\.[6789]\d*x|1\.[123]\d*x|加快版?|降调版?|升调版?|变速版?|倍速|"
    r"sped\s*up|slowed\s*(?:and|&|\+)?\s*reverb|nightcore)|"
    r"纯?伴奏|消音版?|卡拉ok|karaoke|instrumental\s*version|off\s*vocal|minus\s*one|"
    r"3d\s*环绕|8d\s*环绕|\b8d\s*audio\b|ringtone|手机铃声|bgm素材|白噪音|助眠音效|有声书|朗诵|"
    r"\bdj版\b|dj加快|喊麦|串烧|"
    r"[\(（\[【]\s*cover\b|\bcover\s*[:：]|翻唱|翻自\s*|网友改编|同人曲|\|\||念白|片段|demo\b"
    r")",
    re.IGNORECASE,
)

INSTRUMENTAL_TAG_SET = {"轻音乐", "器乐", "钢琴", "纯音乐", "影视原声", "游戏", "New Age", "古典"}
ZH_TAG_SET = {"华语", "粤语", "古风"}

EMO163_LABELS = [
    "Exciting", "Fresh", "Healing", "Joyful", "Lonely", "Melancholic",
    "Missing", "Nostalgic", "Peaceful", "Relaxing", "Romantic", "Touching",
]
EMO163_ZH_MAP = {
    "Exciting": "兴奋",
    "Fresh": "清新",
    "Healing": "治愈",
    "Joyful": "快乐",
    "Lonely": "孤独",
    "Melancholic": "伤感",
    "Missing": "思念",
    "Nostalgic": "怀旧",
    "Peaceful": "安静",
    "Relaxing": "放松",
    "Romantic": "浪漫",
    "Touching": "感动",
}

LANG_LIST = ["zh", "en", "ja", "ko", "instrumental", "other"]
LANG_TO_IDX = {l: i for i, l in enumerate(LANG_LIST)}
LANG_ZH_MAP = {
    "zh": "中文",
    "en": "英文",
    "ja": "日文",
    "ko": "韩文",
    "instrumental": "纯音乐",
    "other": "多语种",
}

# Curated 180+ Romanized/English -> Chinese artist alias map for Spotify alignment
BASE_EN_TO_ZH_ARTIST: dict[str, str] = {
    # Legends & 90s/00s Mandopop / Cantopop
    "jay chou": "周杰伦",
    "eason chan": "陈奕迅",
    "jj lin": "林俊杰",
    "mayday": "五月天",
    "g.e.m.": "邓紫棋",
    "gem": "邓紫棋",
    "g.e.m": "邓紫棋",
    "yoga lin": "林宥嘉",
    "joker xue": "薛之谦",
    "mao buyi": "毛不易",
    "zhou shen": "周深",
    "charlie zhou": "周深",
    "david tao": "陶喆",
    "faye wong": "王菲",
    "jacky cheung": "张学友",
    "leslie cheung": "张国荣",
    "stefanie sun": "孙燕姿",
    "jolin tsai": "蔡依林",
    "khalil fong": "方大同",
    "leehom wang": "王力宏",
    "a-mei": "张惠妹",
    "a-mei chang": "张惠妹",
    "amit": "张惠妹",
    "fish leong": "梁静茹",
    "karen mok": "莫文蔚",
    "ronghao li": "李荣浩",
    "li ronghao": "李荣浩",
    "silence wang": "汪苏泷",
    "vae xu": "许嵩",
    "xu song": "许嵩",
    "hua chenyu": "华晨宇",
    "zhao lei": "赵雷",
    "pu shu": "朴树",
    "wu bai": "伍佰",
    "wu bai & china blue": "伍佰",
    "teresa teng": "邓丽君",
    "wakin chau": "周华健",
    "emil chau": "周华健",
    "jonathan lee": "李宗盛",
    "lo ta-yu": "罗大佑",
    "lo ta yu": "罗大佑",
    "chyi chin": "齐秦",
    "jeff chang": "张信哲",
    "phil chang": "张宇",
    "richie jen": "任贤齐",
    "angela chang": "张韶涵",
    "cyndi wang": "王心凌",
    "rainie yang": "杨丞琳",
    "hebe tien": "田馥甄",
    "s.h.e": "S.H.E",
    "selina jen": "任家萱",
    "ella chen": "陈嘉桦",
    "a-lin": "黄丽玲",
    "tanya chua": "蔡健雅",
    "crowd lu": "卢广仲",
    "rene liu": "刘若英",
    "jam hsiao": "萧敬腾",
    "lala hsu": "徐佳莹",
    "wei bird": "韦礼安",
    "weibird": "韦礼安",
    "eric chou": "周兴哲",
    "sodagreen": "苏打绿",
    "oaeen": "苏打绿",
    "wu qing feng": "吴青峰",
    "qing feng wu": "吴青峰",
    "waa wei": "魏如萱",
    "deserts chang": "张悬",
    "anpu": "安溥",
    "cheer chen": "陈绮贞",
    "joanna wang": "王若琳",
    "sandy lam": "林忆莲",
    "anita mui": "梅艳芳",
    "beyond": "Beyond",
    "paul wong": "黄贯中",
    "miriam yeung": "杨千嬅",
    "joey yung": "容祖儿",
    "hacken lee": "李克勤",
    "hins cheung": "张敬轩",
    "terence lam": "林家谦",
    "keung to": "姜涛",
    "jer lau": "柳应廷",
    "anson lo": "卢瀚霆",
    "ian chan": "陈卓贤",
    "mc cheung": "张天赋",
    "mc $oho & kidnei": "MC 张天赋",
    "janice vidal": "卫兰",
    "kay tse": "谢安琪",
    "fiona sit": "薛凯琪",
    "andy lau": "刘德华",
    "leon lai": "黎明",
    "aaron kwok": "郭富城",
    "alan tam": "谭咏麟",
    "george lam": "林子祥",
    "sally yeh": "叶蒨文",
    "priscilla chan": "陈慧娴",
    "sammi cheng": "郑秀文",
    "gigi leung": "梁咏琪",
    "jordan chan": "陈小春",
    "ekin cheng": "郑伊健",
    "leo ku": "古巨基",
    "pakho chau": "周柏豪",
    "endless": "C AllStar",
    "c allstar": "C AllStar",
    "dear jane": "Dear Jane",
    "rubberband": "RubberBand",
    "jason chan": "陈柏宇",
    "fred cheng": "郑俊弘",
    "hubert wu": "胡鸿钧",
    "jinny ng": "吴若希",
    "hocc": "何韵诗",
    "denise ho": "何韵诗",
    "charmaine fong": "方皓玟",
    "gareth.t": "汤令山",
    "kiri t": "Kiri T",
    "nancy kwai": "归绰峣",
    # Mainland / Indie / Folk / Rock / 2010s-2025 C-Pop
    "jason zhang": "张杰",
    "jane zhang": "张靓颖",
    "chris lee": "李宇春",
    "bibi zhou": "周笔畅",
    "li jian": "李健",
    "xu wei": "许巍",
    "wang feng": "汪峰",
    "cui jian": "崔健",
    "zheng jun": "郑钧",
    "dou wei": "窦唯",
    "dao lang": "刀郎",
    "phoenix legend": "凤凰传奇",
    "chopstick brothers": "筷子兄弟",
    "yu quan": "羽泉",
    "shui mu nian hua": "水木年华",
    "new pants": "新裤子",
    "hedgehog": "刺猬",
    "omnipotent youth society": "万能青年旅店",
    "wan neng qing nian lv dian": "万能青年旅店",
    "re-tros": "重塑雕像的权利",
    "carsick cars": "Carsick Cars",
    "mosaic": "马赛克",
    "click#15": "Click#15",
    "escape plan": "逃跑计划",
    "hiperson": "海朋森",
    "miserable faith": "痛仰乐队",
    "tong yang": "痛仰乐队",
    "black panther": "黑豹乐队",
    "tang dynasty": "唐朝乐队",
    "second hand rose": "二手玫瑰",
    "joyside": "Joyside",
    "the landlord's cats": "房东的猫",
    "fang dong de mao": "房东的猫",
    "chen li": "陈粒",
    "song dongye": "宋冬野",
    "ma di": "马頔",
    "yao shisan": "尧十三",
    "li zhi": "李志",
    "huanzi": "欢子",
    "zhang bichen": "张碧晨",
    "yu wenwen": "于文文",
    "kelly yu": "于文文",
    "hu xia": "胡夏",
    "curley g": "希林娜依·高",
    "curley gao": "希林娜依·高",
    "shan yichun": "单依纯",
    "yichun shan": "单依纯",
    "huang xiaoyun": "黄霄云",
    "ghost huang": "黄霄云",
    "zhang zhehan": "张哲瀚",
    "liu yuning": "摩登兄弟刘宇宁",
    "modern brothers": "摩登兄弟刘宇宁",
    "lay": "张艺兴",
    "lay zhang": "张艺兴",
    "jackson wang": "王嘉尔",
    "luhan": "鹿晗",
    "tao": "黄子韬",
    "z.tao": "黄子韬",
    "jackson yee": "易烊千玺",
    "karry wang": "王俊凯",
    "roy wang": "王源",
    "tfboys": "TFBOYS",
    "caixukun": "蔡徐坤",
    "kun": "蔡徐坤",
    "xiao zhan": "肖战",
    "wang yibo": "王一博",
    "zhou chuanxiong": "周传雄",
    "steve chou": "周传雄",
    "yu kewei": "郁可唯",
    "yisa yu": "郁可唯",
    "della": "丁当",
    "ding dang": "丁当",
    "jiajia": "家家",
    "wei li'an": "韦礼安",
    "bii": "毕书尽",
    "nick chou": "周汤豪",
    "nickthereal": "周汤豪",
    "osn": "高尔宣",
    "osn gao": "高尔宣",
    "shou": "娄峻硕",
    "marz23": "Marz23",
    "mj116": "顽童MJ116",
    "e.so": "瘦子E.SO",
    "mc hotdog": "MC HotDog",
    "chang chen-yue": "张震岳",
    "ayal komod": "张震岳",
    "soft lipa": "蛋堡",
    "eggplantegg": "茄子蛋",
    "accusefive": "告五人",
    "no party for cao dong": "草东没有派对",
    "decajoins": "deca joins",
    "deca joins": "deca joins",
    "sunset rollercoaster": "落日飞车",
    "elephants gym": "大象体操",
    "elephant gym": "大象体操",
    "cosmos people": "宇宙人",
    "mixer": "麋先生",
    "wasted laika": "傻子与白痴",
    "fool and idiot": "傻子与白痴",
    "wen zhaojie": "文兆杰",
    "li haoyu": "李浩宇",
    "fire ex.": "灭火器",
    "831": "八三夭",
    "nine one one": "玖壹壹",
    "9m88": "9m88",
    "karencici": "Karencici",
    "julia wu": "吴卓源",
    "lulu": "黄路梓茵",
    "shi shi": "孙盛希",
    "eve ai": "艾怡良",
    "penny tai": "戴佩妮",
    "sandee chan": "陈珊妮",
    "faith yang": "杨乃文",
    "amanda wang": "王菲",
    "f.i.r.": "F.I.R.",
    "f.i.r": "F.I.R.",
    "nan quan mama": "南拳妈妈",
    "fahrenheit": "飞轮海",
    "5566": "5566",
    "tank": "Tank",
    "evan yo": "蔡旻佑",
    "alan kuo": "柯有伦",
    "gary chaw": "曹格",
    "michael wong": "光良",
    "victor wong": "品冠",
    "nicholas teo": "张栋梁",
    "sam lee": "李圣杰",
    "tiger huang": "黄小琥",
    "ricky hsiao": "萧煌奇",
    "william wei": "韦礼安",
    "jj": "林俊杰",
    "harlem yu": "庾澄庆",
    "jacky wu": "吴宗宪",
    "show lo": "罗志祥",
    "wilber pan": "潘玮柏",
    "will pan": "潘玮柏",
    "cheer": "陈绮贞",
    "taiwan": "taiwan",
    "gai": "GAI周延",
    "gai周延": "GAI周延",
    "vava": "VaVa毛衍七",
    "masiwei": "马思唯",
    "knowknow": "KnowKnow",
    "higher brothers": "Higher Brothers",
    "tizzy t": "TizzyT",
    "jony j": "Jony J",
    "ice": "ICE杨长青",
    "capper": "Capper",
    "pharrell": "Pharrell",
    "lexie liu": "刘柏辛",
    "tia ray": "袁娅维",
    "tiger hu": "胡彦斌",
    "anson hu": "胡彦斌",
    "anson": "胡彦斌",
    "sa dingding": "萨顶顶",
    "tan weiwei": "谭维维",
    "sitar tan": "谭维维",
    "wang sulong": "汪苏泷",
    "xiao bingzhi": "萧秉治",
    "huang zhi": "黄致列",
    "da zhangwei": "大张伟",
    "wowkie zhang": "大张伟",
    "henry lau": "刘宪华",
    "benson": "周兴哲",
    "kelly": "于文文",
    "a-fu": "邓福如",
    "kimi chen": "陈芳语",
    "kimberley chen": "陈芳语",
    "genie chuo": "卓文萱",
    "claire kuo": "郭静",
    "fanfan": "范玮琪",
    "christine fan": "范玮琪",
    "amber kuo": "郭采洁",
    "vivi hsu": "徐若瑄",
    "karen": "莫文蔚",
    "maggie chiang": "江美琪",
    "tarcy su": "苏慧伦",
    "chyi yu": "齐豫",
    "tsaichin": "蔡琴",
    "tsai chin": "蔡琴",
    "fei yu-ching": "费玉清",
    "fei yu ching": "费玉清",
    "hsin": "信乐团",
    "shin": "信",
    "power station": "动力火车",
    "dong li huo che": "动力火车",
    "wu nian": "伍佰",
    "lin zhi xuan": "林志炫",
    "terry lin": "林志炫",
    "a duo": "阿杜",
    "ado": "Ado",  # Careful! Ado is Japanese! handled below
    "ren xian qi": "任贤齐",
    "xie feng": "谢霆锋",
    "nicholas tse": "谢霆锋",
    "edison chen": "陈冠希",
    "mc jin": "欧阳靖",
    "l.m.f.": "LMF",
    "soler": "Soler",
    "mirror": "MIRROR",
    "collar": "COLLAR",
    "error": "ERROR",
    "g.e.m. tang": "邓紫棋",
    "deng zi qi": "邓紫棋",
    "deng li jun": "邓丽君",
    "zhou jie lun": "周杰伦",
    "chen yi xun": "陈奕迅",
    "lin jun jie": "林俊杰",
    "xue zhi qian": "薛之谦",
    "wang fei": "王菲",
    "zhang xue you": "张学友",
    "zhang guo rong": "张国荣",
    "sun yan zi": "孙燕姿",
    "cai yi lin": "蔡依林",
    "zhao yingjun": "赵英俊",
    "ren ran": "任然",
    "liu ke": "刘珂矣",
    "huo zun": "霍尊",
    "he wei": "阿冗",
    "gebi laofan": "隔壁老樊",
    "cheng ai": "程响",
    "yin lin": "银临",
    "he tu": "河图",
    "shuang sheng": "双笙",
    "deng yujun": "等什么君",
    "xiao qu'er": "小曲儿",
    "hita": "HITA",
    "dong zhen": "董贞",
    "xu song": "许嵩",
    "ben xi": "本兮",
    "xiao liang": "徐良",
    "xu liang": "徐良",
    "bye2": "BY2",
    "by2": "BY2",
    "twin": "Twins",
    "twins": "Twins",
    "boomboom": "Twins",
    "boy'z": "Boy'z",
    "shine": "Shine",
    "tat ming pair": "达明一派",
    "beyond hk": "Beyond",
    "wong ka kui": "黄家驹",
    "grasshopper": "草蜢",
    "kwan ching-kit": "关正杰",
    "roman tam": "罗文",
    "danny chan": "陈百强",
    "paula tsui": "徐小凤",
    "jenny tseng": "甄妮",
    "julie su": "苏芮",
    "chang yu-sheng": "张雨生",
    "tom chang": "张雨生",
    "pan yueyun": "潘越云",
    "feng fei-fei": "凤飞飞",
    "liu jia chang": "刘家昌",
    "tsai xing juan": "蔡幸娟",
    "huang an": "黄安",
    "zheng zhihua": "郑智化",
    "zhao chuan": "赵传",
    "wang chieh": "王杰",
    "dave wang": "王杰",
    "yu chengqing": "庾澄庆",
    "wu qixian": "巫启贤",
    "eric moo": "巫启贤",
    "chiang yu-heng": "姜育恒",
    "su rui": "苏芮",
    "valen hsu": "许茹芸",
    "cass phang": "彭羚",
    "tarcy": "苏慧伦",
    "shino lin": "林晓培",
    "landy wen": "温岚",
    "elva hsiao": "萧亚轩",
    "coco lee": "李玟",
    "shunza": "顺子",
    "mavis fan": "范晓萱",
    "taro": "taro",
    "kenji wu": "吴克群",
    "kenji": "吴克群",
    "stanley huang": "黄立行",
    "machik": "麻吉",
    "david": "陶喆",
    "show": "罗志祥",
    "tanko": "Tank",
    "huangling": "黄龄",
    "isabelle huang": "黄龄",
    "sa ding ding": "萨顶顶",
    "tan jing": "谭晶",
    "han hong": "韩红",
    "na ying": "那英",
    "tian zhen": "田震",
    "mao amin": "毛阿敏",
    "liu huan": "刘欢",
    "sun nan": "孙楠",
    "yang kun": "杨坤",
    "yu chuan": "羽泉",
    "sa": "Twins",
    "khalil": "方大同",
    "crowd": "卢广仲",
    "yoga": "林宥嘉",
    "hins": "张敬轩",
    "terence": "林家谦",
    "g.e.m. (鄧紫棋)": "邓紫棋",
    "jay chou (周杰倫)": "周杰伦",
    "eason chan (陳奕迅)": "陈奕迅",
    "jolin tsai (蔡依林)": "蔡依林",
    "mayday (五月天)": "五月天",
    "khalil fong (方大同)": "方大同",
    "yoga lin (林宥嘉)": "林宥嘉",
    "david tao (陶喆)": "陶喆",
    "faye wong (王菲)": "王菲",
    "jj lin (林俊傑)": "林俊杰",
    "leehom wang (王力宏)": "王力宏",
    "stefanie sun (孫燕姿)": "孙燕姿",
    "jacky cheung (張學友)": "张学友",
    "leslie cheung (張國榮)": "张国荣",
    "eric chou (周興哲)": "周兴哲",
    "accusefive (告五人)": "告五人",
    "a-mei (張惠妹)": "张惠妹",
    "hebe tien (田馥甄)": "田馥甄",
    "fish leong (梁靜茹)": "梁静茹",
    "sodagreen (蘇打綠)": "苏打绿",
    "crowd lu (盧廣仲)": "卢广仲",
    "lala hsu (徐佳瑩)": "徐佳莹",
    "cyndi wang (王心凌)": "王心凌",
    "rainie yang (楊丞琳)": "杨丞琳",
    "angela chang (張韶涵)": "张韶涵",
    "waa wei (魏如萱)": "魏如萱",
    "jam hsiao (蕭敬騰)": "萧敬腾",
    "wei bird (韋禮安)": "韦礼安",
    "power station (動力火車)": "动力火车",
}
# Remove overly ambiguous single-word English keys that collide with global pop artists
for _ambig in (
    "ado", "karen", "david", "show", "crowd", "yoga", "hins", "terence", "cheer",
    "jason", "kelly", "sa", "taiwan", "taro", "benson", "lulu", "anson", "shin",
    "khalil", "phil", "pharrell", "tank", "lay", "kun", "ice", "error", "mirror",
    "shine", "collar", "beyond", "mosaic", "hedgehog", "mixer", "escape plan",
    "gem", "amit", "jj", "a-fu", "tanko", "soler", "della",
):
    BASE_EN_TO_ZH_ARTIST.pop(_ambig, None)

EXPLICIT_ROMANIZED_ZH = {
    "higher brothers", "click#15", "mc hotdog", "deca joins", "9m88",
    "karencici", "carsick cars", "jony j", "tizzyt", "c allstar",
    "dear jane", "rubberband", "knowknow",
}

# Common Romanized Japanese / Korean artists & surnames to protect against mislabeling Kanji/C-named OSTs as Chinese
KNOWN_NON_ZH_ROMANIZED = {
    "ado", "yoasobi", "kenshi yonezu", "radwimps", "aimer", "lisa", "hoyo-mix",
    "joe hisaishi", "yuki kajiura", "hiroyuki sawano", "sawanohiroyuki[nzk]",
    "yoko kanno", "nobuo uematsu", "ryuichi sakamoto", "fujii kaze", "vaundy",
    "king gnu", "official hige dandism", "mrs. green apple", "eve", "yorushika",
    "zutomayo", "creepynuts", "one ok rock", "bump of chicken", "aimyon",
    "utada hikaru", "hikaru utada", "ayu", "ayumi hamasaki", "namie amuro",
    "koda kumi", "gen hoshino", "tatsuro yamashita", "mariya takeuchi",
    "miki matsubara", "anri", "casiopea", "t-square", "masayoshi takanaka",
    "iu", "bts", "blackpink", "twice", "newjeans", "aespa", "ive", "le sserafim",
    "seventeen", "stray kids", "exo", "bigbang", "taeyeon", "baekhyun",
    "akmu", "bol4", "heize", "deans", "crush", "zico", "jay park", "bibi",
    "mili", "reol", "mafumafu", "soraru", "hatsune miku", "deco*27", "pinocchiop",
    "kikuo", "natori", "imase", "tuki.", "creepy nuts", "yama", "atarashii gakko!",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def t2s(s: str) -> str:
    if not s:
        return ""
    if _T2S is None or not HANZI_RE.search(s):
        return s
    return _T2S.convert(s)


def has_kana_or_hangul(s: str) -> bool:
    return bool(KANA_HANGUL_RE.search(s)) if s else False


def normalize_artist_token(raw: str) -> str:
    s = t2s(str(raw).strip())
    # If Spotify embeds "English Name (中文名)", extract the Chinese name when clean
    m = re.search(r"[\(（]([^\(\)（）]*[\u4e00-\u9fff][^\(\)（）]*)[\)）]", s)
    if m and not has_kana_or_hangul(m.group(1)):
        s_zh = m.group(1).strip()
        if 1 <= len(s_zh) <= 20:
            return s_zh
    return s


def canonicalize_artist(raw: str, en_to_zh: dict[str, str]) -> str:
    s = normalize_artist_token(raw)
    low = re.sub(r"\s+", " ", s.lower()).strip()
    if low in en_to_zh:
        return en_to_zh[low]
    # Try stripping trailing parenthetical
    low_no_paren = re.sub(r"\s*[\(（].*$", "", low).strip()
    if low_no_paren in en_to_zh:
        return en_to_zh[low_no_paren]
    return s


def clean_artist_list(raw_list: list[str], en_to_zh: dict[str, str]) -> tuple[str, str]:
    seen: list[str] = []
    seen_low: set[str] = set()
    for p in raw_list:
        p = str(p).strip()
        if not p:
            continue
        cp = canonicalize_artist(p, en_to_zh)
        cl = cp.lower()
        if cl not in seen_low:
            seen_low.add(cl)
            seen.append(cp)
        if len(seen) >= 3:
            break
    if not seen:
        return "未知艺人", "未知艺人"
    return ", ".join(seen), seen[0]


def clean_artist_str(raw: object, en_to_zh: dict[str, str] | None = None) -> tuple[str, str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "未知艺人", "未知艺人"
    parts = [p.strip() for p in re.split(r"[,/&、]", str(raw)) if p.strip()]
    return clean_artist_list(parts, en_to_zh or BASE_EN_TO_ZH_ARTIST)


def normalize_title(name: object) -> str:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = t2s(str(name)).replace("《", "").replace("》", "").strip().lower()
    s = s.replace("·", " ").replace("・", " ")
    return MULTI_SPACE_RE.sub(" ", s).strip()


def strip_base_title(norm_title: str) -> str:
    s = DASH_SUFFIX_RE.sub("", norm_title).strip()
    s = FEAT_SUFFIX_RE.sub("", s).strip()
    s = PAREN_SUFFIX_RE.sub("", s).strip()
    return s if len(s) >= 1 else norm_title


def clean_lyric_text(raw: object) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    lines = []
    for line in str(raw).splitlines():
        line = LRC_TIMESTAMP_RE.sub("", line).strip()
        if not line:
            continue
        if LYRIC_META_LINE_RE.match(line):
            continue
        if PURE_INSTRUMENTAL_LYRIC_RE.search(line):
            continue
        # Skip section headers like "主歌1" / "副歌" / "间奏"
        if re.fullmatch(r"(?:主歌|副歌|过渡|间奏|前奏|尾奏|结尾|bridge|verse|chorus|intro|outro)\s*\d*", line, re.IGNORECASE):
            continue
        lines.append(t2s(line))
        if sum(len(x) for x in lines) >= 340:
            break
    return " / ".join(lines)[:340].strip()


def parse_release_year(raw_date: object) -> int:
    if raw_date is None or (isinstance(raw_date, float) and np.isnan(raw_date)):
        return 0
    m = re.match(r"^(\d{4})", str(raw_date).strip())
    if not m:
        return 0
    yr = int(m.group(1))
    return yr if 1950 <= yr <= 2026 else 0


def pack_npz_to_npy(
    npz_path: Path,
    out_npy_path: Path,
    song_id_to_idx: dict[str, int],
    n_songs: int,
    expected_shape: tuple[int, ...],
    desc: str,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Stream sequentially through ZIP entries of an NPZ and write contiguous float16 .npy."""
    log(f"Packing {desc} from {npz_path} -> {out_npy_path} ...")
    full_shape = (n_songs,) + expected_shape
    mmap = np.lib.format.open_memmap(
        str(out_npy_path), mode="w+", dtype=np.float16, shape=full_shape
    )
    present = np.zeros(n_songs, dtype=bool)
    unmatched = 0
    shape_adjusted = 0
    nan_fixed = 0

    t0 = time.time()
    with zipfile.ZipFile(npz_path, "r") as zf:
        infos = zf.infolist()
        total = len(infos)
        for step, info in enumerate(infos, 1):
            key = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            idx = song_id_to_idx.get(key)
            if idx is None:
                unmatched += 1
                continue
            with zf.open(info, "r") as member:
                arr = np.lib.format.read_array(io.BytesIO(member.read()), allow_pickle=False)
            if arr.shape != expected_shape:
                shape_adjusted += 1
                if arr.ndim == 1 and len(expected_shape) == 2 and arr.shape[0] == expected_shape[1]:
                    arr = arr[None, :]
                if arr.ndim != len(expected_shape):
                    continue
                fixed = np.zeros(expected_shape, dtype=np.float32)
                slices = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, expected_shape))
                fixed[slices] = arr[slices]
                arr = fixed
            if not np.isfinite(arr).all():
                nan_fixed += 1
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=-70.8)
            mmap[idx] = arr.astype(np.float16, copy=False)
            present[idx] = True
            if step % 25000 == 0 or step == total:
                elapsed = time.time() - t0
                log(
                    f"  [{desc}] {step}/{total} entries packed in {elapsed:.1f}s "
                    f"(matched={int(present.sum())}, unmatched={unmatched})"
                )

    mmap.flush()
    del mmap
    log(
        f"Finished {desc}: present={int(present.sum())}/{n_songs}, "
        f"unmatched={unmatched}, shape_adjusted={shape_adjusted}, nan_fixed={nan_fixed}"
    )
    return present, unmatched, np.array([shape_adjusted, nan_fixed])


def compute_mel_stats(mel_path: Path, present: np.ndarray, sample_n: int = 10000) -> dict:
    mel = np.load(mel_path, mmap_mode="r")
    valid_idxs = np.flatnonzero(present)
    rng = np.random.default_rng(42)
    pick = rng.choice(valid_idxs, size=min(sample_n, len(valid_idxs)), replace=False)
    pick.sort()
    sub = np.asarray(mel[pick], dtype=np.float64)
    return {
        "mel_mean": float(sub.mean()),
        "mel_std": float(sub.std()),
        "mel_min_sample": float(sub.min()),
        "mel_max_sample": float(sub.max()),
    }


def compute_s16k_clean_and_splits(songs: pd.DataFrame, mel_present: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce exact v1 clean mask + cold_val (2%) / cold_test (8%) split before any relabeling."""
    n = len(songs)
    is_valid = np.ones(n, dtype=bool)
    names = songs["name"].tolist()
    # Match v1's comma-based primary artist and title normalization for bit-exact split parity
    raw_artists = songs["artist"].tolist()
    v1_prim = []
    for raw in raw_artists:
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            v1_prim.append("未知艺人")
        else:
            parts = [p.strip() for p in str(raw).split(",") if p.strip()]
            v1_prim.append(parts[0] if parts else "未知艺人")

    v1_norm = [
        re.sub(r"\s+", " ", str(x).replace("《", "").replace("》", "").strip().lower())
        if isinstance(x, str) else ""
        for x in names
    ]
    n_pl = songs["n_playlists"].to_numpy(dtype=np.int64)
    has_raw_lyric = songs["lyric"].fillna("").str.len().to_numpy() > 12
    song_ids = songs["song_id"].to_numpy(dtype=np.int64)

    v1_junk = re.compile(
        r"(?:"
        r"type\s*beat|"
        r"(?:^|\s|[\[【(\"“])free(?:[\]】)\"”]|\s+beat)|"
        r"(?:0\.[789]x|1\.[123]x|加快版|降调版|升调版|变速版|翻自\s*)|"
        r"纯?伴奏|消音版?|3d\s*环绕|8d\s*环绕|"
        r"\bdj版\b|dj加快|喊麦|手机铃声|bgm素材|白噪音|助眠音效|有声书|朗诵"
        r")",
        re.IGNORECASE,
    )
    for i, nm in enumerate(names):
        if not isinstance(nm, str) or not nm.strip():
            is_valid[i] = False
            continue
        s = nm.strip()
        if len(s) > 80 or v1_junk.search(s):
            is_valid[i] = False

    best_by_key: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    for i in range(n):
        if not is_valid[i]:
            continue
        key = (v1_norm[i], v1_prim[i].strip().lower())
        score = (int(n_pl[i]), 1 if has_raw_lyric[i] else 0, -int(song_ids[i]))
        prev = best_by_key.get(key)
        if prev is None or score > prev[:3]:
            best_by_key[key] = (score[0], score[1], score[2], i)

    clean_mask = np.zeros(n, dtype=bool)
    for rec in best_by_key.values():
        clean_mask[rec[3]] = True

    rng = np.random.default_rng(20261216)
    eligible = clean_mask & (n_pl >= 2) & mel_present
    langs = songs["language"].astype(str).to_numpy()
    is_cold_val = np.zeros(n, dtype=bool)
    is_cold_test = np.zeros(n, dtype=bool)
    for lang in np.unique(langs):
        idxs = np.flatnonzero(eligible & (langs == lang))
        if len(idxs) < 20:
            continue
        perm = rng.permutation(idxs)
        n_val = max(1, int(round(0.02 * len(perm))))
        n_test = max(1, int(round(0.08 * len(perm))))
        is_cold_val[perm[:n_val]] = True
        is_cold_test[perm[n_val : n_val + n_test]] = True

    return clean_mask, is_cold_val, is_cold_test


def describe_spotify_acoustics(feat_row: np.ndarray) -> str:
    """Create concise Chinese acoustic tags from raw Spotify audio features for BGE prompt."""
    # feat_row: [tempo, key, mode, dance, energy, loud, speech, acoust, instr, live, val]
    parts = []
    tempo, _, mode, dance, energy, _, speech, acoust, instr, _, val = feat_row
    if np.isfinite(tempo) and tempo > 20:
        if tempo >= 128:
            parts.append(f"快节奏{int(round(tempo))}BPM")
        elif tempo <= 82:
            parts.append(f"慢板{int(round(tempo))}BPM")
    if np.isfinite(acoust) and acoust >= 0.65:
        parts.append("原声民谣感")
    if np.isfinite(energy):
        if energy >= 0.72:
            parts.append("高能量律动")
        elif energy <= 0.35:
            parts.append("舒缓抒情")
    if np.isfinite(val):
        if val <= 0.30:
            parts.append("忧郁伤感氛围")
        elif val >= 0.70:
            parts.append("欢快明朗")
    if np.isfinite(speech) and speech >= 0.22:
        parts.append("说唱节奏念白")
    if np.isfinite(instr) and instr >= 0.65:
        parts.append("器乐编排为主")
    elif mode == 0 and np.isfinite(energy) and energy < 0.6:
        parts.append("小调深情")
    return " ".join(parts[:3])


def download_hf_file(repo_id: str, filename: str, raw_dir: Path, resume: bool = True) -> Path:
    dest = raw_dir / repo_id.replace("/", "__") / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if resume and dest.exists() and dest.stat().st_size > 1000:
        log(f"  cached local: {repo_id}/{filename} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return dest
    log(f"  downloading: {repo_id}/{filename} ...")
    p = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        local_dir=str(raw_dir / repo_id.replace("/", "__")),
    )
    pth = Path(p)
    log(f"  ready: {repo_id}/{filename} ({pth.stat().st_size / (1024**2):.1f} MB)")
    return pth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/work_v2")
    parser.add_argument("--old-work-dir", type=str, default="/content/work")
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--text-batch-size", type=int, default=512)
    parser.add_argument("--max-huge-zh-add", type=int, default=90000)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    old_work_dir = Path(args.old_work_dir)
    raw_dir = work_dir / "raw"
    data_dir = work_dir / "data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # =========================================================================
    # STEP 1: joyfuljune/S16k (base 169,148 rows with 30s spectrograms & vggish)
    # =========================================================================
    log("=== [1/5] Loading joyfuljune/S16k ===")
    already_packed = (
        args.resume
        and (data_dir / "mel_fp16.npy").exists()
        and (data_dir / "vggish_fp16.npy").exists()
        and (data_dir / "mel_present.npy").exists()
        and (data_dir / "has_vggish.npy").exists()
    )
    s16k_files = [
        "songs.parquet",
        "playlists.parquet",
        "song_playlist.parquet",
        "tag_taxonomy.parquet",
    ]
    if not already_packed:
        s16k_files.extend(["songs_169148_vggish.npz", "spectrograms_169148.npz"])
    else:
        log("  --resume: detected packed mel_fp16.npy & vggish_fp16.npy, skipping 19 GB .npz downloads")
    s16k_paths: dict[str, Path] = {}
    for fn in s16k_files:
        # Check if old_work_dir still has it
        old_cand = old_work_dir / "raw" / fn
        if args.resume and old_cand.exists() and old_cand.stat().st_size > 1000:
            s16k_paths[fn] = old_cand
            log(f"  reusing old_work raw: {fn}")
        else:
            s16k_paths[fn] = download_hf_file("joyfuljune/S16k", fn, raw_dir, resume=args.resume)

    s16k_songs = pd.read_parquet(s16k_paths["songs.parquet"])
    s16k_playlists = pd.read_parquet(s16k_paths["playlists.parquet"])
    s16k_edges = pd.read_parquet(s16k_paths["song_playlist.parquet"])
    taxonomy = pd.read_parquet(s16k_paths["tag_taxonomy.parquet"])
    n_s16k = len(s16k_songs)
    assert n_s16k == 169148, f"Expected 169148 S16k songs, got {n_s16k}"
    log(f"S16k loaded: songs={n_s16k}, playlists={len(s16k_playlists)}, edges={len(s16k_edges)}")

    song_id_to_s16k_idx = {str(int(sid)): i for i, sid in enumerate(s16k_songs["song_id"].to_numpy(dtype=np.int64))}
    song_id_int_to_s16k_idx = {int(sid): i for i, sid in enumerate(s16k_songs["song_id"].to_numpy(dtype=np.int64))}

    # Pack mel & vggish into data_dir/mel_fp16.npy & vggish_fp16.npy (or reuse)
    mel_path = data_dir / "mel_fp16.npy"
    vgg_path = data_dir / "vggish_fp16.npy"
    mel_present = None
    vgg_present = None

    for cand_dir in (data_dir, old_work_dir / "data"):
        if args.resume and (cand_dir / "mel_fp16.npy").exists() and (cand_dir / "vggish_fp16.npy").exists():
            m_mm = np.load(cand_dir / "mel_fp16.npy", mmap_mode="r")
            v_mm = np.load(cand_dir / "vggish_fp16.npy", mmap_mode="r")
            if m_mm.shape == (n_s16k, 64, 469) and v_mm.shape == (n_s16k, 31, 128):
                if cand_dir != data_dir:
                    log(f"Linking existing mel/vggish from {cand_dir}...")
                    os.symlink(cand_dir / "mel_fp16.npy", mel_path) if not mel_path.exists() else None
                    os.symlink(cand_dir / "vggish_fp16.npy", vgg_path) if not vgg_path.exists() else None
                mp = np.load(cand_dir / "mel_present.npy") if (cand_dir / "mel_present.npy").exists() else None
                vp = np.load(cand_dir / "has_vggish.npy") if (cand_dir / "has_vggish.npy").exists() else None
                if mp is not None and vp is not None and mp.sum() >= 0.99 * n_s16k:
                    mel_present = mp
                    vgg_present = vp
                    log(f"Reused mel_fp16 ({int(mp.sum())}/{n_s16k}) & vggish_fp16 ({int(vp.sum())}/{n_s16k})")
                    break

    if mel_present is None:
        mel_present, _, _ = pack_npz_to_npy(
            s16k_paths["spectrograms_169148.npz"], mel_path, song_id_to_s16k_idx, n_s16k, (64, 469), "spectrograms"
        )
    if vgg_present is None:
        vgg_present, _, _ = pack_npz_to_npy(
            s16k_paths["songs_169148_vggish.npz"], vgg_path, song_id_to_s16k_idx, n_s16k, (31, 128), "vggish"
        )
    np.save(data_dir / "mel_present.npy", mel_present)
    np.save(data_dir / "has_vggish.npy", vgg_present)

    if not args.keep_raw:
        for fn in ("spectrograms_169148.npz", "songs_169148_vggish.npz"):
            if fn in s16k_paths and s16k_paths[fn].exists() and not s16k_paths[fn].is_symlink():
                s16k_paths[fn].unlink()
                log(f"Removed {fn} to free disk")

    mel_stats = compute_mel_stats(mel_path, mel_present)
    log(f"Mel stats: mean={mel_stats['mel_mean']:.3f}, std={mel_stats['mel_std']:.3f}")

    # Preserve EXACT v1 cold_val & cold_test BEFORE any relabeling or external enrichment
    s16k_clean_mask, s16k_cold_val, s16k_cold_test = compute_s16k_clean_and_splits(s16k_songs, mel_present)
    s16k_cold_any = s16k_cold_val | s16k_cold_test
    s16k_warm_song = (~s16k_cold_any) & mel_present
    log(f"Preserved S16k exact splits: warm={int(s16k_warm_song.sum())}, cold_val={int(s16k_cold_val.sum())}, cold_test={int(s16k_cold_test.sum())}")

    # Build normalized S16k table and fix language mislabeling ("instrumental" with Chinese lyrics/tags)
    tag_cols_74 = taxonomy["column"].tolist()
    assert len(tag_cols_74) == 74
    tag_zh_74 = taxonomy["zh"].tolist()
    s16k_tags_mat = s16k_songs[tag_cols_74].fillna(0).to_numpy(dtype=np.float32)

    s16k_cleaned_artists = [clean_artist_str(x, BASE_EN_TO_ZH_ARTIST) for x in s16k_songs["artist"].tolist()]
    s16k_clean_artist = [x[0] for x in s16k_cleaned_artists]
    s16k_prim_artist = [x[1] for x in s16k_cleaned_artists]
    s16k_names = [t2s(str(x)) if isinstance(x, str) else "" for x in s16k_songs["name"].tolist()]
    s16k_norm_titles = [normalize_title(x) for x in s16k_names]
    s16k_base_titles = [strip_base_title(x) for x in s16k_norm_titles]
    s16k_raw_lyrics = [clean_lyric_text(x) for x in s16k_songs["lyric"].tolist()]
    s16k_langs = s16k_songs["language"].astype(str).tolist()
    s16k_n_pl = s16k_songs["n_playlists"].fillna(0).to_numpy(dtype=np.int32).copy()

    # Build top_tags for S16k & detect instrumental/zh tags
    s16k_top_tags: list[list[str]] = []
    relabeled_zh = 0
    for i in range(n_s16k):
        row = s16k_tags_mat[i]
        nz = np.flatnonzero(row > 0)
        if len(nz) > 0:
            order = nz[np.argsort(-row[nz], kind="stable")][:3]
            tt = [tag_zh_74[j] for j in order]
        else:
            tt = []
        s16k_top_tags.append(tt)

        # Fix mislabeled S16k Chinese songs (preserve original language on cold_test/cold_val ONLY?
        # Wait: language relabeling improves serving catalog accuracy; keep cold eval fair by checking cold language in S16k too)
        if s16k_langs[i] in ("instrumental", "unknown"):
            has_zh_tag = any(tag_zh_74[j] in ZH_TAG_SET for j in nz)
            has_inst_tag = any(tag_zh_74[j] in INSTRUMENTAL_TAG_SET for j in nz)
            n_hanzi_lyric = len(HANZI_RE.findall(s16k_raw_lyrics[i]))
            n_hanzi_title = len(HANZI_RE.findall(s16k_names[i]))
            if not has_kana_or_hangul(s16k_names[i] + s16k_clean_artist[i]):
                if has_zh_tag or n_hanzi_lyric >= 8 or (n_hanzi_title >= 2 and not has_inst_tag):
                    s16k_langs[i] = "zh"
                    relabeled_zh += 1
        elif s16k_langs[i] not in ("zh", "en", "ja", "ko", "instrumental"):
            s16k_langs[i] = "other"

    log(f"Relabeled {relabeled_zh} mislabeled S16k songs -> 'zh'; total S16k zh={sum(l == 'zh' for l in s16k_langs)}")

    # Build known artist sets from S16k (strictly require Hanzi in al to avoid ASCII tokens like 'en'/'zero')
    ja_ko_artists_lower: set[str] = set()
    zh_artists_lower: set[str] = (
        {v.lower() for v in BASE_EN_TO_ZH_ARTIST.values() if HANZI_RE.search(v)}
        | set(EXPLICIT_ROMANIZED_ZH)
    )
    for i in range(n_s16k):
        al = s16k_prim_artist[i].strip().lower()
        if not al or al == "未知艺人":
            continue
        if s16k_langs[i] == "zh":
            if HANZI_RE.search(al):
                zh_artists_lower.add(al)
        elif s16k_langs[i] in ("ja", "ko") and s16k_n_pl[i] >= 1:
            if not HANZI_RE.search(al):
                ja_ko_artists_lower.add(al)
    ja_ko_artists_lower = (ja_ko_artists_lower - set(BASE_EN_TO_ZH_ARTIST.keys()) - zh_artists_lower) | KNOWN_NON_ZH_ROMANIZED

    # Extract clean playlist splits on S16k (v1 parity)
    s16k_pl_id_to_idx = {int(pid): i for i, pid in enumerate(s16k_playlists["playlist_id"].to_numpy(dtype=np.int64))}
    edge_s = s16k_edges["song_id"].to_numpy(dtype=np.int64)
    edge_p = s16k_edges["playlist_id"].to_numpy(dtype=np.int64)
    s16k_edge_pl, s16k_edge_song = [], []
    for sid, pid in zip(edge_s, edge_p):
        si = song_id_int_to_s16k_idx.get(int(sid))
        pi = s16k_pl_id_to_idx.get(int(pid))
        if si is not None and pi is not None:
            s16k_edge_pl.append(pi)
            s16k_edge_song.append(si)

    s16k_pl_arr = np.asarray(s16k_edge_pl, dtype=np.int32)
    s16k_so_arr = np.asarray(s16k_edge_song, dtype=np.int32)
    pairs_u = np.unique(s16k_pl_arr.astype(np.int64) * n_s16k + s16k_so_arr.astype(np.int64))
    s16k_pl_arr = (pairs_u // n_s16k).astype(np.int32)
    s16k_so_arr = (pairs_u % n_s16k).astype(np.int32)

    s16k_pl_warm: dict[int, list[int]] = defaultdict(list)
    for pi, si in zip(s16k_pl_arr.tolist(), s16k_so_arr.tolist()):
        if s16k_warm_song[si]:
            s16k_pl_warm[pi].append(si)

    rng_sp = np.random.default_rng(20261216)
    eligible_s16k_pls = np.array([pi for pi, lst in s16k_pl_warm.items() if len(lst) >= 6], dtype=np.int32)
    perm_pls = rng_sp.permutation(eligible_s16k_pls)
    n_pl_val = int(round(0.05 * len(perm_pls)))
    n_pl_test = int(round(0.10 * len(perm_pls)))
    val_pls = np.sort(perm_pls[:n_pl_val])
    test_pls = np.sort(perm_pls[n_pl_val : n_pl_val + n_pl_test])
    eval_pl_set = set(val_pls.tolist()) | set(test_pls.tolist())

    conf_map = {"official": 3.0, "vip": 1.8, "normal": 1.0}
    s16k_pl_weights = [
        float(conf_map.get(str(c), 1.0) * min(2.5, 1.0 + 0.15 * np.log1p(max(0.0, float(pc)))))
        for c, pc in zip(s16k_playlists["confidence"].tolist(), s16k_playlists["play_count"].fillna(0).tolist())
    ]

    # Collect S16k train playlist names for lyric-less warm song context
    s16k_pl_titles = s16k_playlists["name"].fillna("").astype(str).tolist()
    train_pl_titles_by_song: dict[int, list[str]] = defaultdict(list)
    for pi, si in zip(s16k_pl_arr.tolist(), s16k_so_arr.tolist()):
        if pi not in eval_pl_set and not s16k_cold_any[si]:
            pn = t2s(s16k_pl_titles[pi]).strip()
            if pn and len(train_pl_titles_by_song[si]) < 6:
                train_pl_titles_by_song[si].append(pn[:32])

    # =========================================================================
    # STEP 2: Genius-Society/emo163 (playlist co-occurrence + 12 emotion tags)
    # =========================================================================
    log("=== [2/5] Ingesting Genius-Society/emo163 ===")
    emo_tags = np.zeros((n_s16k, len(EMO163_LABELS)), dtype=np.uint8)
    emo_label_to_col = {lbl: idx for idx, lbl in enumerate(EMO163_LABELS)}
    emo_pl_to_songs: dict[str, set[int]] = defaultdict(set)
    emo_matched_rows = 0

    for split_fn in ("data/songs-train.jsonl", "data/songs-valid.jsonl", "data/songs-test.jsonl"):
        p_emo = download_hf_file("Genius-Society/emo163", split_fn, raw_dir, resume=args.resume)
        with open(p_emo, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = orjson.loads(line) if orjson else json.loads(line)
                try:
                    sid = int(obj["id"])
                except (ValueError, TypeError):
                    continue
                si = song_id_int_to_s16k_idx.get(sid)
                if si is None:
                    continue
                emo_matched_rows += 1
                pid_str = str(obj.get("playlist", ""))
                if pid_str and pid_str not in s16k_pl_id_to_idx:
                    emo_pl_to_songs[pid_str].add(si)
                # Never add external tag supervision onto held-out cold_val/cold_test songs!
                if not s16k_cold_any[si]:
                    col = emo_label_to_col.get(str(obj.get("label", "")))
                    if col is not None:
                        emo_tags[si, col] = 1

    # Add genuinely new emo163 playlists (>= 2 warm songs; track counts only on non-cold songs)
    extra_pl_edges_pl: list[int] = []
    extra_pl_edges_song: list[int] = []
    extra_pl_weights: list[float] = []
    pl_offset = len(s16k_playlists)
    emo_new_pls = 0
    emo_train_edges = 0
    emo_song_pl_inc = np.zeros(n_s16k, dtype=np.int32)

    for pid_str, sset in emo_pl_to_songs.items():
        warm_members = sorted(si for si in sset if s16k_warm_song[si])
        if len(sset) >= 2:
            for si in sset:
                if not s16k_cold_any[si]:
                    emo_song_pl_inc[si] += 1
        if len(warm_members) >= 2:
            pi = pl_offset
            pl_offset += 1
            emo_new_pls += 1
            extra_pl_weights.append(1.2)
            for si in warm_members:
                extra_pl_edges_pl.append(pi)
                extra_pl_edges_song.append(si)
                emo_train_edges += 1

    s16k_n_pl_plus_emo = s16k_n_pl + emo_song_pl_inc
    log(f"emo163 done: matched_edges={emo_matched_rows}, new_pls={emo_new_pls}, new_train_edges={emo_train_edges}")

    # =========================================================================
    # Lookup dictionaries across existing S16k songs
    # =========================================================================
    key_to_song_idx: dict[tuple[str, str], int] = {}
    title_to_candidates: dict[str, list[int]] = defaultdict(list)

    for i in range(n_s16k):
        if not s16k_clean_mask[i]:
            continue
        nt = s16k_norm_titles[i]
        pa_low = s16k_prim_artist[i].strip().lower()
        if nt:
            title_to_candidates[nt].append(i)
            if pa_low and pa_low != "未知艺人":
                k = (nt, pa_low)
                if k not in key_to_song_idx or s16k_n_pl[i] > s16k_n_pl[key_to_song_idx[k]]:
                    key_to_song_idx[k] = i
        bt = s16k_base_titles[i]
        if bt and bt != nt:
            title_to_candidates[bt].append(i)
            if pa_low and pa_low != "未知艺人":
                kb = (bt, pa_low)
                if kb not in key_to_song_idx:
                    key_to_song_idx[kb] = i

    # Dynamic catalog record list (starts with all 169,148 S16k songs)
    cat_songs: list[dict] = []
    for i in range(n_s16k):
        cat_songs.append({
            "song_id": int(s16k_songs["song_id"].iloc[i]),
            "name": s16k_names[i],
            "clean_artist": s16k_clean_artist[i],
            "primary_artist": s16k_prim_artist[i],
            "norm_title": s16k_norm_titles[i],
            "base_title": s16k_base_titles[i],
            "language": s16k_langs[i],
            "lyric": s16k_raw_lyrics[i],
            "n_s16k_pl": int(s16k_n_pl[i]),
            "n_emo_pl": int(emo_song_pl_inc[i]),
            "n_sp_pl": 0,
            "top_tags": s16k_top_tags[i],
            "is_clean": bool(s16k_clean_mask[i]),
            "is_cold_val": bool(s16k_cold_val[i]),
            "is_cold_test": bool(s16k_cold_test[i]),
            "audio_row_idx": i if mel_present[i] else -1,
            "source": "s16k",
            "spotify_id": "",
            "album": "",
            "year": 0,
            "duration_ms": 0,
            "track_pop": 0.0,
            "artist_pop": 0.0,
            "acoustics": None,
        })

    # =========================================================================
    # STEP 3: Xiaojy061212/LIN3046-Chinese-Lyrics-Dataset (102k Mandarin hits)
    # =========================================================================
    log("=== [3/5] Ingesting LIN3046-Chinese-Lyrics-Dataset ===")
    p_lin = download_hf_file(
        "Xiaojy061212/LIN3046-Chinese-Lyrics-Dataset", "data/cleaned_lyrics.json", raw_dir, resume=args.resume
    )
    with open(p_lin, "r", encoding="utf-8") as f:
        lin_items = orjson.loads(f.read()) if orjson else json.load(f)
    log(f"LIN3046 loaded: {len(lin_items)} raw rows")

    lin_backfilled_s16k = 0
    lin_best_new: dict[tuple[str, str], dict] = {}
    for obj in lin_items:
        raw_name = str(obj.get("name", "")).strip()
        raw_singer = str(obj.get("singer", "")).strip()
        raw_lyric = str(obj.get("lyric", "")).strip()
        if not raw_name or not raw_singer or len(raw_name) > 80:
            continue
        name_s = t2s(raw_name)
        if has_kana_or_hangul(name_s + raw_singer) or JUNK_NAME_RE.search(name_s):
            continue
        cl_art, prim_art = clean_artist_str(raw_singer, BASE_EN_TO_ZH_ARTIST)
        if prim_art in ("未知艺人", "群星", "Various Artists", "华语群星"):
            # Skip vague "Various Artists" unless artist has Hanzi? keep real solo/band names
            pass
        pa_low = prim_art.lower()
        if pa_low in KNOWN_NON_ZH_ROMANIZED:
            continue
        lyric_clean = clean_lyric_text(raw_lyric)
        if len(lyric_clean) < 28 or len(HANZI_RE.findall(lyric_clean)) < 8:
            continue
        nt = normalize_title(name_s)
        bt = strip_base_title(nt)
        if not nt or len(nt) < 1:
            continue

        # Check match in S16k
        hit_i = key_to_song_idx.get((nt, pa_low)) or key_to_song_idx.get((bt, pa_low))
        if hit_i is not None:
            # Never touch cold_val/cold_test!
            if not cat_songs[hit_i]["is_cold_val"] and not cat_songs[hit_i]["is_cold_test"]:
                if len(cat_songs[hit_i]["lyric"]) < 8:
                    cat_songs[hit_i]["lyric"] = lyric_clean
                    lin_backfilled_s16k += 1
                if cat_songs[hit_i]["language"] in ("instrumental", "unknown", "other"):
                    cat_songs[hit_i]["language"] = "zh"
            continue

        k = (nt, pa_low)
        prev = lin_best_new.get(k)
        if prev is None or len(lyric_clean) > len(prev["lyric"]):
            lin_best_new[k] = {
                "name": name_s,
                "clean_artist": cl_art,
                "primary_artist": prim_art,
                "norm_title": nt,
                "base_title": bt,
                "lyric": lyric_clean,
            }

    lin_added = 0
    next_synth_id = 9_000_000_000
    for (nt, pa_low), rec in lin_best_new.items():
        # Filter out obvious demo titles or ultra-obscure junk if needed, keep clean lyrics
        idx_new = len(cat_songs)
        cat_songs.append({
            "song_id": next_synth_id,
            "name": rec["name"],
            "clean_artist": rec["clean_artist"],
            "primary_artist": rec["primary_artist"],
            "norm_title": nt,
            "base_title": rec["base_title"],
            "language": "zh",
            "lyric": rec["lyric"],
            "n_s16k_pl": 0,
            "n_emo_pl": 0,
            "n_sp_pl": 0,
            "top_tags": [],
            "is_clean": True,
            "is_cold_val": False,
            "is_cold_test": False,
            "audio_row_idx": -1,
            "source": "lin3046",
            "spotify_id": "",
            "album": "",
            "year": 0,
            "duration_ms": 0,
            "track_pop": 0.0,
            "artist_pop": 0.0,
            "acoustics": None,
        })
        next_synth_id += 1
        lin_added += 1
        zh_artists_lower.add(pa_low)
        key_to_song_idx[(nt, pa_low)] = idx_new
        title_to_candidates[nt].append(idx_new)
        if rec["base_title"] and rec["base_title"] != nt:
            key_to_song_idx.setdefault((rec["base_title"], pa_low), idx_new)
            title_to_candidates[rec["base_title"]].append(idx_new)

    log(f"LIN3046 done: backfilled_s16k_lyrics={lin_backfilled_s16k}, added_new_zh_songs={lin_added}")

    # =========================================================================
    # STEP 4: External Playlists (MPD 100k + Deezer 16.7k)
    # =========================================================================
    log("=== [4/5] Ingesting MPD (100k playlists) + Deezer (16.7k playlists) ===")

    known_cjk_title_set = {k for k in title_to_candidates.keys() if HANZI_RE.search(k)}
    known_all_title_set = set(title_to_candidates.keys())

    sp_track_meta: dict[str, tuple[str, str, str, list[str], str, int, int, int]] = {}
    sp_raw_playlists: list[tuple[str, int, list[str]]] = []
    ascii_artist_cjk_titles: dict[str, list[str]] = defaultdict(list)
    json_loads = orjson.loads if orjson else json.loads

    def consider_ext_track(
        tid: str, tname: object, arts: list[str], alb_name: object, rel_yr: int, pop: int, dur: int, out_tids: list[str]
    ) -> None:
        if not tid or not tname:
            return
        tn_str = str(tname).strip()
        if not tn_str or len(tn_str) > 80:
            return
        if not arts:
            return
        tname_s = t2s(tn_str)
        if has_kana_or_hangul(tname_s):
            return
        nt = normalize_title(tname_s)
        bt = strip_base_title(nt)
        a0_raw = str(arts[0]).strip()
        if not a0_raw or has_kana_or_hangul(a0_raw):
            return
        a0_norm = normalize_artist_token(a0_raw)
        a0_low = a0_norm.lower()

        is_cjk_title = len(HANZI_RE.findall(tname_s)) >= 1
        is_known_zh_art = (a0_low in zh_artists_lower) or (a0_low in BASE_EN_TO_ZH_ARTIST) or bool(HANZI_RE.search(a0_norm))
        is_title_in_cat = (nt in known_all_title_set) or (bt in known_all_title_set)
        if not (is_cjk_title or is_known_zh_art or is_title_in_cat):
            return

        if tid not in sp_track_meta:
            alb_s = t2s(str(alb_name or "").strip())[:60]
            sp_track_meta[tid] = (tname_s, nt, bt, [str(x).strip() for x in arts[:3] if str(x).strip()], alb_s, int(rel_yr), int(pop), int(dur))
            if is_cjk_title and (not HANZI_RE.search(a0_raw)) and (nt in known_cjk_title_set):
                if len(HANZI_RE.findall(nt)) >= 2 and a0_low not in BASE_EN_TO_ZH_ARTIST:
                    ascii_artist_cjk_titles[a0_low].append(nt)
        out_tids.append(tid)

    # 4a. jaxliu/Spotify_Million_Playlist_Dataset_Challenge (100 JSON slices = 100k playlists)
    mpd_dir = raw_dir / "jaxliu__mpd"
    mpd_data_dir = mpd_dir / "data"
    if not (args.resume and mpd_data_dir.exists() and len(list(mpd_data_dir.glob("*.json"))) >= 95):
        log("  downloading jaxliu/Spotify_Million_Playlist_Dataset_Challenge (data/*.json)...")
        snapshot_download(
            repo_id="jaxliu/Spotify_Million_Playlist_Dataset_Challenge",
            repo_type="dataset",
            allow_patterns="data/*.json",
            local_dir=str(mpd_dir),
            max_workers=8,
        )
    mpd_files = sorted(mpd_data_dir.glob("*.json"))
    t_mpd = time.time()
    n_mpd_pls = 0
    for fi, mf in enumerate(mpd_files, 1):
        with open(mf, "rb") as f:
            doc = json_loads(f.read())
        for pl in doc.get("playlists") or []:
            n_mpd_pls += 1
            pl_name = t2s(str(pl.get("name", "")).strip())
            followers = int(pl.get("num_followers") or 0)
            matched_tids: list[str] = []
            for tr in pl.get("tracks") or []:
                uri = str(tr.get("track_uri") or "")
                tid = uri.split(":")[-1] if ":" in uri else uri
                an = tr.get("artist_name") or ""
                consider_ext_track(
                    tid,
                    tr.get("track_name"),
                    [str(an)] if an else [],
                    tr.get("album_name") or "",
                    0,
                    0,
                    int(tr.get("duration_ms") or 0),
                    matched_tids,
                )
            if len(matched_tids) >= 2:
                sp_raw_playlists.append((pl_name, followers, matched_tids))
        if fi % 25 == 0 or fi == len(mpd_files):
            log(f"  [MPD] {fi}/{len(mpd_files)} slices ({n_mpd_pls:,} pls) in {time.time() - t_mpd:.1f}s | kept={len(sp_raw_playlists):,}, uniq_tr={len(sp_track_meta):,}")

    if not args.keep_raw and mpd_dir.exists():
        shutil.rmtree(mpd_dir, ignore_errors=True)
        log("Removed jaxliu__mpd to free disk")

    # 4b. LeData/media-metadata-deezer-playlists (16,724 playlists)
    dz_files = ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]
    n_dz_pls = 0
    for dz_fn in dz_files:
        p_dz = download_hf_file("LeData/media-metadata-deezer-playlists", dz_fn, raw_dir, resume=args.resume)
        dz_df = pd.read_parquet(p_dz, columns=["title", "fans", "tracks"])
        for pl_title, fans, tr_list in zip(dz_df["title"].tolist(), dz_df["fans"].tolist(), dz_df["tracks"].tolist()):
            n_dz_pls += 1
            if tr_list is None or (isinstance(tr_list, float) and np.isnan(tr_list)):
                continue
            pl_name = t2s(str(pl_title or "").strip())
            try:
                flw = int(fans or 0)
            except Exception:
                flw = 0
            matched_tids = []
            for raw_tr in list(tr_list):
                if isinstance(raw_tr, dict):
                    td = raw_tr
                elif isinstance(raw_tr, str):
                    try:
                        td = ast.literal_eval(raw_tr)
                    except Exception:
                        continue
                else:
                    continue
                if not isinstance(td, dict):
                    continue
                tn = str(td.get("title") or "").strip()
                ar = str(td.get("artist") or "").strip()
                if not tn or not ar:
                    continue
                tid = f"dz:{ar.lower()}:{tn.lower()}"
                consider_ext_track(
                    tid,
                    tn,
                    [ar],
                    td.get("album") or "",
                    0,
                    0,
                    int((td.get("duration_seconds") or 0) * 1000),
                    matched_tids,
                )
            if len(matched_tids) >= 2:
                sp_raw_playlists.append((pl_name, flw, matched_tids))
        if not args.keep_raw and p_dz.exists():
            p_dz.unlink()

    log(f"Finished MPD ({n_mpd_pls:,}) + Deezer ({n_dz_pls:,}): candidate_pls={len(sp_raw_playlists):,}, uniq_tracks={len(sp_track_meta):,}")

    # Auto-discover additional Romanized/English -> Chinese artist aliases!
    en_to_zh = dict(BASE_EN_TO_ZH_ARTIST)
    discovered_aliases = 0
    for asc_low, cjk_titles in ascii_artist_cjk_titles.items():
        if len(asc_low) < 5 or asc_low in KNOWN_NON_ZH_ROMANIZED or asc_low in ja_ko_artists_lower:
            continue
        vote = Counter()
        for nt in cjk_titles:
            for ci in title_to_candidates.get(nt, []):
                pa_cand = cat_songs[ci]["primary_artist"]
                if HANZI_RE.search(pa_cand) and pa_cand != "未知艺人":
                    vote[pa_cand] += 1
        if not vote:
            continue
        best_zh, cnt = vote.most_common(1)[0]
        if cnt >= 4 and cnt / max(1, len(cjk_titles)) >= 0.70:
            en_to_zh[asc_low] = best_zh
            zh_artists_lower.add(best_zh.lower())
            discovered_aliases += 1
    log(f"Auto-discovered {discovered_aliases} additional EN->ZH artist aliases (total alias map={len(en_to_zh)})")

    # Resolve sp_track_meta onto cat_songs OR add new clean Chinese songs
    tid_to_cat_idx: dict[str, int] = {}
    sp25_added_zh = 0
    sp25_matched_existing = 0

    for tid, (tname_s, nt, bt, arts_raw, alb_name, rel_yr, pop, dur) in sp_track_meta.items():
        cl_art, prim_art = clean_artist_list(arts_raw, en_to_zh)
        pa_low = prim_art.lower()
        if pa_low in KNOWN_NON_ZH_ROMANIZED or pa_low in ja_ko_artists_lower:
            continue

        # 1) Direct (title, artist) match against existing S16k + LIN3046
        hit = key_to_song_idx.get((nt, pa_low)) or key_to_song_idx.get((bt, pa_low))
        if hit is not None:
            tid_to_cat_idx[tid] = hit
            sp25_matched_existing += 1
            cs = cat_songs[hit]
            if not cs["spotify_id"]:
                cs["spotify_id"] = tid
                if rel_yr > 0 and cs["year"] == 0:
                    cs["year"] = rel_yr
                if alb_name and not cs["album"]:
                    cs["album"] = alb_name
                if dur > 0 and cs["duration_ms"] == 0:
                    cs["duration_ms"] = dur
                if pop > cs["track_pop"]:
                    cs["track_pop"] = float(pop)
            continue

        # 2) Strictly harvest only genuine Chinese songs (Hanzi title+artist or >=2 Hanzi title or verified Hanzi/C-pop artist)
        if JUNK_NAME_RE.search(tname_s):
            continue
        if dur > 0 and (dur < 55_000 or dur > 660_000):
            continue
        n_hanzi_t = len(HANZI_RE.findall(tname_s))
        is_zh_art = bool(HANZI_RE.search(prim_art)) or (pa_low in EXPLICIT_ROMANIZED_ZH)
        if not ((n_hanzi_t >= 2) or (n_hanzi_t >= 1 and is_zh_art) or is_zh_art):
            continue

        idx_new = len(cat_songs)
        cat_songs.append({
            "song_id": next_synth_id,
            "name": tname_s,
            "clean_artist": cl_art,
            "primary_artist": prim_art,
            "norm_title": nt,
            "base_title": bt,
            "language": "zh",
            "lyric": "",
            "n_s16k_pl": 0,
            "n_emo_pl": 0,
            "n_sp_pl": 0,
            "top_tags": [],
            "is_clean": True,
            "is_cold_val": False,
            "is_cold_test": False,
            "audio_row_idx": -1,
            "source": "mpd_deezer",
            "spotify_id": tid,
            "album": alb_name,
            "year": rel_yr,
            "duration_ms": dur,
            "track_pop": float(pop),
            "artist_pop": 0.0,
            "acoustics": None,
        })
        next_synth_id += 1
        sp25_added_zh += 1
        if HANZI_RE.search(prim_art):
            zh_artists_lower.add(pa_low)
        key_to_song_idx[(nt, pa_low)] = idx_new
        if bt and bt != nt:
            key_to_song_idx.setdefault((bt, pa_low), idx_new)
        tid_to_cat_idx[tid] = idx_new

    # Materialize resolved external playlists & split Chinese eval playlists (>=5 zh songs) into 85/5/10
    sp_resolved_pls: list[tuple[str, int, list[int], int]] = []  # (name, followers, song_idxs, n_zh)
    for pl_name, followers, tids in sp_raw_playlists:
        sidxs = []
        seen_s = set()
        for tid in tids:
            si = tid_to_cat_idx.get(tid)
            if si is None or si in seen_s:
                continue
            # Never leak S16k cold_val or cold_test songs into external playlist edges
            if cat_songs[si]["is_cold_val"] or cat_songs[si]["is_cold_test"]:
                continue
            seen_s.add(si)
            sidxs.append(si)
        if len(sidxs) >= 2:
            n_zh_in_pl = sum(1 for si in sidxs if cat_songs[si]["language"] == "zh")
            sp_resolved_pls.append((pl_name, followers, sidxs, n_zh_in_pl))

    # Eligible external Chinese eval playlists: >= 5 clean Chinese songs and <= 150 songs
    elig_sp_zh = [i for i, (_, _, sidxs, n_zh) in enumerate(sp_resolved_pls) if n_zh >= 5 and len(sidxs) <= 150]
    rng_sp2 = np.random.default_rng(20261217)
    perm_sp2 = rng_sp2.permutation(elig_sp_zh)
    n_sp_val = int(round(0.05 * len(perm_sp2)))
    n_sp_test = int(round(0.10 * len(perm_sp2)))
    val_sp_set = set(perm_sp2[:n_sp_val].tolist())
    test_sp_set = set(perm_sp2[n_sp_val : n_sp_val + n_sp_test].tolist())

    sp_train_pls: list[int] = []
    sp_val_pls: list[int] = []
    sp_test_pls: list[int] = []
    sp_all_edge_pl: list[int] = []
    sp_all_edge_song: list[int] = []
    sp_pl_weights: list[float] = []

    for i_sp, (pl_name, followers, sidxs, n_zh) in enumerate(sp_resolved_pls):
        pi = pl_offset
        pl_offset += 1
        is_eval = (i_sp in val_sp_set) or (i_sp in test_sp_set)
        w = min(2.5, 1.0 + 0.12 * np.log1p(max(0, followers))) * (4.0 if n_zh >= 2 else 0.25)
        sp_pl_weights.append(float(w))
        if i_sp in val_sp_set:
            sp_val_pls.append(pi)
        elif i_sp in test_sp_set:
            sp_test_pls.append(pi)
        elif len(sidxs) <= 180 and (n_zh >= 2 or len(sidxs) >= 3):
            sp_train_pls.append(pi)

        for si in sidxs:
            sp_all_edge_pl.append(pi)
            sp_all_edge_song.append(si)
            cat_songs[si]["n_sp_pl"] += 1
            if (not is_eval) and pl_name and len(train_pl_titles_by_song[si]) < 6:
                train_pl_titles_by_song[si].append(pl_name[:32])

    del sp_raw_playlists, sp_track_meta, ascii_artist_cjk_titles
    log(
        f"Spotify 2025 done: matched_existing={sp25_matched_existing}, added_zh={sp25_added_zh}, "
        f"resolved_pls={len(sp_resolved_pls)} (train_zh_cand={len(sp_train_pls)}, val_sp={len(sp_val_pls)}, test_sp={len(sp_test_pls)})"
    )

    # =========================================================================
    # STEP 5: GildasLeDrogoff/spotify-huge-track-analysis-dataset (56M tracks)
    # =========================================================================
    log("=== [5/5] Streaming spotify-huge-track-analysis-dataset (56.28M rows) ===")
    p_huge = download_hf_file(
        "GildasLeDrogoff/spotify-huge-track-analysis-dataset", "spotify-huge-audio-features.parquet", raw_dir, resume=args.resume
    )

    needed_cols = [
        "track_id", "artist_name", "track_name", "album_name", "album_release_date",
        "duration_ms", "track_popularity", "artist_popularity",
        "tempo", "key", "mode", "danceability", "energy", "loudness",
        "speechiness", "acousticness", "instrumentalness", "liveness", "valence",
    ]
    pf = pq.ParquetFile(p_huge)
    n_huge_total = pf.metadata.num_rows
    log(f"Parquet opened: {n_huge_total:,} rows, {pf.num_row_groups} row groups")

    # Vectorized prefilter targets in Arrow
    existing_tid_pa = pa.array([cs["spotify_id"] for cs in cat_songs if cs["spotify_id"]], type=pa.string())
    existing_art_pa = pa.array(
        sorted({cs["primary_artist"].lower() for cs in cat_songs if cs["primary_artist"] != "未知艺人"} | set(en_to_zh.keys())),
        type=pa.string(),
    )

    seen_huge_tids: set[str] = set()
    huge_enriched = 0
    huge_zh_candidates: dict[tuple[str, str], dict] = {}
    scanned = 0
    t_h = time.time()

    for batch in pf.iter_batches(batch_size=1_000_000, columns=needed_cols):
        scanned += len(batch)
        tr_col = pc.fill_null(batch["track_name"], "")
        ar_col = pc.fill_null(batch["artist_name"], "")
        tid_col = pc.fill_null(batch["track_id"], "")

        m_tid = pc.is_in(tid_col, value_set=existing_tid_pa)
        m_art = pc.is_in(pc.utf8_lower(ar_col), value_set=existing_art_pa)
        try:
            m_han_t = pc.match_substring_regex(tr_col, r"\p{Han}")
            m_han_a = pc.match_substring_regex(ar_col, r"\p{Han}")
        except Exception:
            m_han_t = pc.match_substring_regex(tr_col, r"[\x{4e00}-\x{9fff}]")
            m_han_a = pc.match_substring_regex(ar_col, r"[\x{4e00}-\x{9fff}]")

        # Keep rows touching existing IDs/artists OR containing any Hanzi
        keep = pc.fill_null(pc.or_kleene(pc.or_kleene(m_tid, m_art), pc.or_kleene(m_han_t, m_han_a)), False)
        sub = batch.filter(keep)
        if len(sub) == 0:
            continue

        d = sub.to_pydict()
        for j in range(len(d["track_id"])):
            tid = d["track_id"][j]
            if not tid or tid in seen_huge_tids:
                continue
            seen_huge_tids.add(tid)

            tname_raw = d["track_name"][j] or ""
            aname_raw = d["artist_name"][j] or ""
            if not tname_raw or not aname_raw or len(tname_raw) > 80:
                continue
            if has_kana_or_hangul(tname_raw) or has_kana_or_hangul(aname_raw):
                continue

            ac_vec = np.array([
                float(d["tempo"][j] or 0.0),
                float(d["key"][j] or 0.0),
                float(d["mode"][j] or 0.0),
                float(d["danceability"][j] or 0.0),
                float(d["energy"][j] or 0.0),
                float(d["loudness"][j] or -8.0),
                float(d["speechiness"][j] or 0.0),
                float(d["acousticness"][j] or 0.0),
                float(d["instrumentalness"][j] or 0.0),
                float(d["liveness"][j] or 0.0),
                float(d["valence"][j] or 0.0),
            ], dtype=np.float32)

            dur = int(d["duration_ms"][j] or 0)
            t_pop = float(d["track_popularity"][j] or 0.0)
            a_pop = float(d["artist_popularity"][j] or 0.0)
            yr = parse_release_year(d["album_release_date"][j])
            alb = t2s(str(d["album_name"][j] or "").strip())[:60]

            # Check direct Spotify ID match first
            hit = tid_to_cat_idx.get(tid)
            tname_s = t2s(tname_raw.strip())
            nt = normalize_title(tname_s)
            bt = strip_base_title(nt)
            cl_art, prim_art = clean_artist_str(aname_raw, en_to_zh)
            pa_low = prim_art.lower()

            if hit is None:
                hit = key_to_song_idx.get((nt, pa_low)) or key_to_song_idx.get((bt, pa_low))

            if hit is not None:
                cs = cat_songs[hit]
                # Enrich warm & expanded songs with real 12D acoustics (never leak cold_val/cold_test if non-Spotify? Wait: audio features come from external Spotify, keep cold_val/cold_test pure audio)
                if (not cs["is_cold_val"]) and (not cs["is_cold_test"]):
                    if cs["acoustics"] is None or t_pop > cs["track_pop"]:
                        cs["acoustics"] = ac_vec
                        cs["track_pop"] = max(cs["track_pop"], t_pop)
                        cs["artist_pop"] = max(cs["artist_pop"], a_pop)
                        if not cs["spotify_id"]:
                            cs["spotify_id"] = tid
                        if yr > 0 and cs["year"] == 0:
                            cs["year"] = yr
                        if alb and not cs["album"]:
                            cs["album"] = alb
                        if dur > 0 and cs["duration_ms"] == 0:
                            cs["duration_ms"] = dur
                        huge_enriched += 1
                continue

            # Candidate for harvesting as a NEW Chinese song!
            if JUNK_NAME_RE.search(tname_s):
                continue
            if dur < 60_000 or dur > 600_000:
                continue
            if pa_low in KNOWN_NON_ZH_ROMANIZED or pa_low in ja_ko_artists_lower:
                continue

            is_known_zh_art = (pa_low in zh_artists_lower) or bool(HANZI_RE.search(prim_art)) or (pa_low in EXPLICIT_ROMANIZED_ZH)
            n_hanzi_t = len(HANZI_RE.findall(tname_s))

            if is_known_zh_art:
                # Known C-pop artist or Hanzi artist name: allow quality tracks
                if not (t_pop >= 8.0 or a_pop >= 25.0):
                    continue
                if n_hanzi_t == 0 and a_pop < 30.0:
                    continue
            else:
                # Unknown ASCII artist with Chinese title: strict check to filter out pure-Kanji anime OSTs
                if n_hanzi_t < 2:
                    continue
                if ac_vec[8] >= 0.65:  # high instrumentalness
                    continue
                if t_pop < 18.0:
                    continue

            k_new = (nt, pa_low)
            prev = huge_zh_candidates.get(k_new)
            if prev is None or (t_pop, a_pop) > (prev["track_pop"], prev["artist_pop"]):
                huge_zh_candidates[k_new] = {
                    "tid": tid,
                    "name": tname_s,
                    "clean_artist": cl_art,
                    "primary_artist": prim_art,
                    "norm_title": nt,
                    "base_title": bt,
                    "album": alb,
                    "year": yr,
                    "duration_ms": dur,
                    "track_pop": t_pop,
                    "artist_pop": a_pop,
                    "acoustics": ac_vec,
                }

        if scanned % 10_000_000 == 0 or scanned >= n_huge_total:
            log(
                f"  [SpotifyHuge] {scanned:,}/{n_huge_total:,} ({time.time() - t_h:.1f}s) | "
                f"enriched={huge_enriched}, new_zh_pool={len(huge_zh_candidates)}"
            )

    if not args.keep_raw and p_huge.exists():
        p_huge.unlink()
        log("Removed spotify-huge-audio-features.parquet to free disk")

    # Sort harvested Spotify-Huge Chinese tracks by (track_pop, artist_pop, year) and keep top max_huge_zh_add
    sorted_huge = sorted(
        huge_zh_candidates.values(),
        key=lambda x: (x["track_pop"], x["artist_pop"], x["year"]),
        reverse=True,
    )[: args.max_huge_zh_add]
    for rec in sorted_huge:
        cat_songs.append({
            "song_id": next_synth_id,
            "name": rec["name"],
            "clean_artist": rec["clean_artist"],
            "primary_artist": rec["primary_artist"],
            "norm_title": rec["norm_title"],
            "base_title": rec["base_title"],
            "language": "zh",
            "lyric": "",
            "n_s16k_pl": 0,
            "n_emo_pl": 0,
            "n_sp_pl": 0,
            "top_tags": [],
            "is_clean": True,
            "is_cold_val": False,
            "is_cold_test": False,
            "audio_row_idx": -1,
            "source": "spotify_huge",
            "spotify_id": rec["tid"],
            "album": rec["album"],
            "year": rec["year"],
            "duration_ms": rec["duration_ms"],
            "track_pop": rec["track_pop"],
            "artist_pop": rec["artist_pop"],
            "acoustics": rec["acoustics"],
        })
        next_synth_id += 1

    log(f"Spotify Huge added {len(sorted_huge)} Chinese tracks (from {len(huge_zh_candidates)} qualified candidates)")
    del huge_zh_candidates, seen_huge_tids

    # =========================================================================
    # STEP 6: Popularity Calibration, Metadata Features, Artist IDs, BGE Text
    # =========================================================================
    n_total = len(cat_songs)
    log(f"=== [6/6] Finalizing {n_total:,} unified catalog songs ===")

    # Compute artist-level popularity aggregate for LIN3046 calibration
    artist_max_pop: dict[str, int] = defaultdict(int)
    for cs in cat_songs:
        p_approx = cs["n_s16k_pl"] + cs["n_emo_pl"] + cs["n_sp_pl"] + int(max(0.0, (cs["track_pop"] - 12.0) / 3.0))
        pa_low = cs["primary_artist"].lower()
        if p_approx > artist_max_pop[pa_low]:
            artist_max_pop[pa_low] = p_approx

    cal_n_pl = np.zeros(n_total, dtype=np.int32)
    artist_song_counts = Counter(cs["primary_artist"] for cs in cat_songs)
    # Vocabulary of artists appearing >= 2 times
    valid_artists = sorted([a for a, c in artist_song_counts.items() if c >= 2 and a != "未知艺人"])
    artist_vocab = {a: idx + 1 for idx, a in enumerate(valid_artists)}
    num_artists = len(artist_vocab) + 1
    artist_id_arr = np.zeros(n_total, dtype=np.int32)

    # Collect raw 11D acoustic vectors to standardize
    ac_rows = [cs["acoustics"] for cs in cat_songs if cs["acoustics"] is not None]
    if ac_rows:
        ac_mat = np.stack(ac_rows, axis=0).astype(np.float64)
        # cols: tempo(0), key(1), mode(2), dance(3), energy(4), loud(5), speech(6), acoust(7), instr(8), live(9), val(10)
        ac_mean = ac_mat.mean(axis=0)
        ac_std = np.maximum(ac_mat.std(axis=0), 1e-4)
    else:
        ac_mean = np.zeros(11, dtype=np.float64)
        ac_std = np.ones(11, dtype=np.float64)

    # 22-dim meta_feat_fp16:
    # 0..11: std(tempo), sin(key), cos(key), mode, std(dance, energy, loud, speech, acoust, instr, live, val)
    # 12: has_spotify_feat, 13: has_lyric, 14: norm_year, 15: norm_duration
    # 16..21: lang 6-way one-hot
    meta_feat = np.zeros((n_total, 22), dtype=np.float32)
    audio_row_idx = np.full(n_total, -1, dtype=np.int32)
    has_lyric = np.zeros(n_total, dtype=bool)
    tags_86 = np.zeros((n_total, 86), dtype=np.uint8)
    tags_86[:n_s16k, :74] = (s16k_tags_mat > 0).astype(np.uint8)
    tags_86[:n_s16k, 74:86] = emo_tags

    texts_to_encode: list[str] = []
    text_row_idxs: list[int] = []

    for i, cs in enumerate(cat_songs):
        audio_row_idx[i] = cs["audio_row_idx"]
        artist_id_arr[i] = artist_vocab.get(cs["primary_artist"], 0)

        p_raw = cs["n_s16k_pl"] + cs["n_emo_pl"] + cs["n_sp_pl"]
        p_spot = int(round(max(0.0, (cs["track_pop"] - 12.0) / 3.0))) if cs["track_pop"] > 0 else 0
        if cs["source"] == "s16k":
            p_cal = max(p_raw, p_spot)
        elif cs["source"] == "lin3046":
            ap = artist_max_pop.get(cs["primary_artist"].lower(), 0)
            p_lin = 3 if ap >= 15 else (2 if ap >= 3 else 1)
            p_cal = max(p_raw, p_spot, p_lin)
        else:
            p_cal = max(1, p_raw, p_spot)
        cal_n_pl[i] = p_cal

        ac = cs["acoustics"]
        ac_desc = ""
        if ac is not None and np.isfinite(ac).all():
            meta_feat[i, 0] = np.clip((ac[0] - ac_mean[0]) / ac_std[0], -4.0, 4.0)
            ang = 2.0 * np.pi * (ac[1] % 12.0) / 12.0
            meta_feat[i, 1] = np.sin(ang)
            meta_feat[i, 2] = np.cos(ang)
            meta_feat[i, 3] = 1.0 if ac[2] >= 0.5 else -1.0
            cont_src = [3, 4, 5, 6, 7, 8, 9, 10]
            for j_out, j_in in enumerate(cont_src, start=4):
                meta_feat[i, j_out] = np.clip((ac[j_in] - ac_mean[j_in]) / ac_std[j_in], -4.0, 4.0)
            meta_feat[i, 12] = 1.0
            ac_desc = describe_spotify_acoustics(ac)

        has_lyr = len(cs["lyric"]) >= 8
        has_lyric[i] = has_lyr
        meta_feat[i, 13] = 1.0 if has_lyr else 0.0
        if cs["year"] >= 1950:
            meta_feat[i, 14] = np.clip((cs["year"] - 2005.0) / 15.0, -3.0, 2.0)
        if cs["duration_ms"] >= 30_000:
            meta_feat[i, 15] = np.clip(((cs["duration_ms"] / 1000.0) - 240.0) / 90.0, -2.5, 4.0)
        l_idx = LANG_TO_IDX.get(cs["language"], LANG_TO_IDX["other"])
        meta_feat[i, 16 + l_idx] = 1.0

        # Build zero-leakage rich text prompt for BGE-small-zh-v1.5
        # STRICT RULE: For cold_val/cold_test songs, ONLY encode if has_lyr (matching v1 parity without extra leakage!)
        if cs["is_cold_val"] or cs["is_cold_test"]:
            if has_lyr:
                lzh = LANG_ZH_MAP.get(cs["language"], "多语种")
                texts_to_encode.append(f"{lzh}歌曲 {cs['name']} - {cs['primary_artist']}：{cs['lyric']}")
                text_row_idxs.append(i)
            continue

        lzh = LANG_ZH_MAP.get(cs["language"], "多语种")
        extra_bits = []
        if cs["year"] >= 1950:
            extra_bits.append(f"{cs['year']}年")
        if cs["album"]:
            extra_bits.append(f"专辑《{cs['album']}》")
        pl_ctx = list(dict.fromkeys(train_pl_titles_by_song.get(i, [])))[:3]
        if pl_ctx:
            extra_bits.append("歌单氛围:" + "/".join(pl_ctx))
        if ac_desc:
            extra_bits.append("曲风特征:" + ac_desc)
        meta_str = f"（{' '.join(extra_bits)}）" if extra_bits else ""
        lyr_part = f"：{cs['lyric']}" if has_lyr else ""
        prompt = f"{lzh}歌曲 {cs['name']} - {cs['primary_artist']}{meta_str}{lyr_part}"
        texts_to_encode.append(prompt[:420])
        text_row_idxs.append(i)

    # Encode all texts using BAAI/bge-small-zh-v1.5
    text_emb_path = data_dir / "text_emb_fp16.npy"
    log(f"Encoding {len(texts_to_encode):,}/{n_total:,} prompts with BAAI/bge-small-zh-v1.5 ...")
    emb_mm = np.lib.format.open_memmap(str(text_emb_path), mode="w+", dtype=np.float16, shape=(n_total, 512))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-zh-v1.5")
    enc_m = AutoModel.from_pretrained("BAAI/bge-small-zh-v1.5").to(device).eval()
    if device == "cuda":
        enc_m = enc_m.half()
    has_text = np.zeros(n_total, dtype=bool)
    t_enc = time.time()
    bs = args.text_batch_size
    with torch.inference_mode():
        for s in range(0, len(texts_to_encode), bs):
            e = min(s + bs, len(texts_to_encode))
            tk = tok(texts_to_encode[s:e], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            cls = enc_m(**tk).last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls.float(), p=2, dim=-1).cpu().numpy().astype(np.float16)
            idxs_chunk = text_row_idxs[s:e]
            emb_mm[idxs_chunk] = cls
            has_text[idxs_chunk] = True
            if (s // bs) % 50 == 0 or e == len(texts_to_encode):
                log(f"  [BGE] {e:,}/{len(texts_to_encode):,} ({time.time() - t_enc:.1f}s)")
    emb_mm.flush()
    del emb_mm, enc_m

    np.save(data_dir / "meta_feat_fp16.npy", meta_feat.astype(np.float16))
    np.save(data_dir / "artist_id.npy", artist_id_arr)
    np.save(data_dir / "audio_row_idx.npy", audio_row_idx)
    np.save(data_dir / "has_lyric.npy", has_lyric)
    np.save(data_dir / "has_text.npy", has_text)
    np.save(data_dir / "tags_86.npy", tags_86)
    taxonomy.to_parquet(data_dir / "tag_taxonomy.parquet", index=False)

    # Combine all playlist edges & splits into splits_v2.npz
    all_pl_weights = np.array(s16k_pl_weights + extra_pl_weights + sp_pl_weights, dtype=np.float32)

    all_edge_pl = np.concatenate([
        s16k_pl_arr,
        np.asarray(extra_pl_edges_pl, dtype=np.int32),
        np.asarray(sp_all_edge_pl, dtype=np.int32),
    ])
    all_edge_song = np.concatenate([
        s16k_so_arr,
        np.asarray(extra_pl_edges_song, dtype=np.int32),
        np.asarray(sp_all_edge_song, dtype=np.int32),
    ])

    # S16k training edges (exclude val/test playlists and cold_val/cold_test songs)
    s16k_tr_mask = np.array(
        [bool(s16k_warm_song[si] and (pi not in eval_pl_set)) for pi, si in zip(s16k_pl_arr.tolist(), s16k_so_arr.tolist())],
        dtype=bool,
    )
    tr_s16k_pl = np.concatenate([s16k_pl_arr[s16k_tr_mask], np.asarray(extra_pl_edges_pl, dtype=np.int32)])
    tr_s16k_so = np.concatenate([s16k_so_arr[s16k_tr_mask], np.asarray(extra_pl_edges_song, dtype=np.int32)])
    n_pl_total = len(all_pl_weights)
    pl_c1 = np.bincount(tr_s16k_pl, minlength=n_pl_total)
    valid1 = pl_c1[tr_s16k_pl] >= 2
    tr_s16k_pl = tr_s16k_pl[valid1]
    tr_s16k_so = tr_s16k_so[valid1]

    # Spotify 2025 training edges
    sp_train_set = set(sp_train_pls)
    sp_tr_mask = np.array([pi in sp_train_set for pi in sp_all_edge_pl], dtype=bool)
    tr_sp_pl = np.asarray(sp_all_edge_pl, dtype=np.int32)[sp_tr_mask]
    tr_sp_so = np.asarray(sp_all_edge_song, dtype=np.int32)[sp_tr_mask]
    if len(tr_sp_pl) > 0:
        pl_c2 = np.bincount(tr_sp_pl, minlength=n_pl_total)
        valid2 = pl_c2[tr_sp_pl] >= 2
        tr_sp_pl = tr_sp_pl[valid2]
        tr_sp_so = tr_sp_so[valid2]

    # Flag songs in warm S16k training vs expanded songs
    is_warm_s16k = np.zeros(n_total, dtype=bool)
    is_warm_s16k[:n_s16k] = s16k_warm_song
    is_cold_val = np.array([cs["is_cold_val"] for cs in cat_songs], dtype=bool)
    is_cold_test = np.array([cs["is_cold_test"] for cs in cat_songs], dtype=bool)
    is_clean_cand = np.array([cs["is_clean"] for cs in cat_songs], dtype=bool)
    is_zh = np.array([cs["language"] == "zh" for cs in cat_songs], dtype=bool)

    all_train_pl = np.concatenate([tr_s16k_pl, tr_sp_pl])
    all_train_so = np.concatenate([tr_s16k_so, tr_sp_so])
    tr_song_deg = np.bincount(all_train_so, minlength=n_total).astype(np.float32)
    song_inv_pop = 1.0 / np.sqrt(np.maximum(1.0, tr_song_deg))

    np.savez_compressed(
        data_dir / "splits_v2.npz",
        is_warm_s16k=is_warm_s16k,
        is_cold_val=is_cold_val,
        is_cold_test=is_cold_test,
        val_pls=val_pls,
        test_pls=test_pls,
        sp_val_pls=np.asarray(sorted(sp_val_pls), dtype=np.int32),
        sp_test_pls=np.asarray(sorted(sp_test_pls), dtype=np.int32),
        all_edge_pl=all_edge_pl,
        all_edge_song=all_edge_song,
        train_s16k_pl=tr_s16k_pl,
        train_s16k_song=tr_s16k_so,
        train_sp_pl=tr_sp_pl,
        train_sp_song=tr_sp_so,
        pl_weights=all_pl_weights,
        song_inv_pop=song_inv_pop,
        is_zh=is_zh,
    )

    songs_meta_df = pd.DataFrame({
        "idx": np.arange(n_total, dtype=np.int32),
        "song_id": [cs["song_id"] for cs in cat_songs],
        "name": [cs["name"] for cs in cat_songs],
        "clean_artist": [cs["clean_artist"] for cs in cat_songs],
        "primary_artist": [cs["primary_artist"] for cs in cat_songs],
        "norm_title": [cs["norm_title"] for cs in cat_songs],
        "base_title": [cs["base_title"] for cs in cat_songs],
        "language": [cs["language"] for cs in cat_songs],
        "n_playlists": cal_n_pl,
        "n_s16k_playlists": [cs["n_s16k_pl"] for cs in cat_songs],
        "is_clean_candidate": is_clean_cand,
        "audio_row_idx": audio_row_idx,
        "top_tags": [cs["top_tags"] for cs in cat_songs],
        "source": [cs["source"] for cs in cat_songs],
        "year": [cs["year"] for cs in cat_songs],
    })
    songs_meta_df.to_parquet(data_dir / "songs_v2.parquet", index=False)

    # Audit clean counts & 36-star Mandopop coverage!
    clean_df = songs_meta_df[songs_meta_df["is_clean_candidate"]]
    clean_langs = clean_df["language"].value_counts().to_dict()
    source_counts = clean_df["source"].value_counts().to_dict()
    stars = [
        "周杰伦", "陈奕迅", "林俊杰", "邓紫棋", "薛之谦", "毛不易", "五月天", "孙燕姿", "陶喆",
        "王菲", "张学友", "张国荣", "许嵩", "汪苏泷", "李荣浩", "告五人", "周深", "华晨宇",
        "方大同", "蔡依林", "赵雷", "朴树", "伍佰", "梁静茹", "莫文蔚", "张惠妹", "林宥嘉",
        "单依纯", "张杰", "王力宏", "房东的猫", "陈粒", "万能青年旅店", "草东没有派对", "凤凰传奇", "刀郎",
    ]
    star_counts = {s: int(clean_df["clean_artist"].str.contains(re.escape(s), na=False).sum()) for s in stars}

    stats = {
        **mel_stats,
        "n_total": n_total,
        "n_clean_candidates": int(len(clean_df)),
        "n_clean_zh": int(clean_langs.get("zh", 0)),
        "num_artists": int(num_artists),
        "clean_langs": clean_langs,
        "source_counts": source_counts,
        "star_coverage": star_counts,
        "emo163_matched_edges": emo_matched_rows,
        "emo163_new_pls": emo_new_pls,
        "lin3046_backfilled_s16k": lin_backfilled_s16k,
        "lin3046_added": lin_added,
        "sp2025_added_zh": sp25_added_zh,
        "sp2025_val_pls": len(sp_val_pls),
        "sp2025_test_pls": len(sp_test_pls),
        "huge_enriched": huge_enriched,
        "huge_added_zh": len(sorted_huge),
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(data_dir / "audio_stats_v2.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    log(f"CLEAN CATALOG SUMMARY: total={len(clean_df):,}, zh={clean_langs.get('zh', 0):,}, langs={clean_langs}")
    log(f"STAR COVERAGE SAMPLE: { {k: star_counts[k] for k in ['周杰伦', '林宥嘉', '单依纯', '万能青年旅店', '告五人', '陈奕迅', '林俊杰', '邓紫棋']} }")
    log(f"prepare_v2_zh.py complete in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
