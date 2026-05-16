#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
主动推荐系统
基于用户偏好学习和内容分类的智能推荐引擎
实现流程图中的推荐系统核心功能
"""

import asyncio
import json
import time
import traceback
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict, Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import jieba
import jieba.analyse
import random
import re
from core.debug_control import debug_print
from core.redis_utils import get_user_data, save_user_data, get_redis_client
from client.llm_client import MultiModelClient


@dataclass
class ContentCategory:
    """内容分类数据结构"""
    category_id: str
    name: str
    parent_id: Optional[str] = None
    description: str = ""
    keywords: List[str] = None
    weight: float = 1.0
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class UserPreference:
    """用户偏好数据结构"""
    user_id: str
    category_id: str
    preference_score: float  # 0-1之间的偏好分数
    interaction_count: int = 0
    last_interaction: str = ""
    keywords: List[str] = None
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []
        if not self.last_interaction:
            self.last_interaction = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not self.created_at:
            self.created_at = self.last_interaction
        if not self.updated_at:
            self.updated_at = self.last_interaction


@dataclass
class RecommendationItem:
    """推荐内容项"""
    item_id: str
    title: str
    content: str
    category_id: str
    subcategory_id: Optional[str] = None
    keywords: List[str] = None
    score: float = 0.0
    reason: str = ""
    created_at: str = ""

    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class ContentCategoryManager:
    """内容分类管理器"""
    
    def __init__(self):
        self.categories: Dict[str, ContentCategory] = {}
        self.subcategories: Dict[str, List[str]] = defaultdict(list)
        self.keyword_index: Dict[str, List[str]] = defaultdict(list)
        # 本地模糊匹配索引（基于TF-IDF）
        self._tfidf = None
        self._cat_ids_order: List[str] = []
        self._cat_matrix = None
        self._load_default_categories()
        # 在加载完成后构建文本索引，增强模糊匹配能力
        try:
            self._build_text_index()
        except Exception:
            pass
    
    def _load_default_categories(self):
        """加载默认分类体系"""
        default_categories = [
            # 大类
            ContentCategory("health", "健康养生", description="健康、医疗、养生相关内容", 
                          keywords=["健康", "医疗", "养生", "保健", "疾病", "治疗", "康复"]),
            ContentCategory("entertainment", "娱乐休闲", description="娱乐、休闲、游戏相关内容",
                          keywords=["娱乐", "休闲", "游戏", "音乐", "电影", "综艺", "搞笑"]),
            ContentCategory("education", "学习教育", description="教育、学习、知识相关内容",
                          keywords=["教育", "学习", "知识", "课程", "培训", "技能", "考试"]),
            ContentCategory("lifestyle", "生活服务", description="日常生活、服务相关内容",
                          keywords=["生活", "服务", "购物", "美食", "旅游", "家居", "时尚"]),
            ContentCategory("technology", "科技数码", description="科技、数码、互联网相关内容",
                          keywords=["科技", "数码", "互联网", "手机", "电脑", "AI", "创新"]),
            ContentCategory("news", "新闻资讯", description="新闻、资讯、时事相关内容",
                          keywords=["新闻", "资讯", "时事", "政治", "经济", "社会", "国际"]),
            ContentCategory("sports", "体育运动", description="体育赛事与运动相关内容",
                          keywords=["体育", "足球", "篮球", "网球", "奥运", "比赛", "冠军"]),
            ContentCategory("finance", "财经金融", description="财经、股票、基金、宏观经济",
                          keywords=["财经", "经济", "股票", "基金", "利率", "通胀", "货币"]),
            ContentCategory("culture", "文化历史", description="文化、历史、艺术、人文",
                          keywords=["文化", "历史", "艺术", "人文", "非遗", "文学", "考古"]),
            ContentCategory("auto", "汽车出行", description="汽车、新能源、出行相关",
                          keywords=["汽车", "新能源", "电车", "充电", "出行", "车展", "交规"]),
            ContentCategory("house", "房产家居", description="房产政策、楼市与家居",
                          keywords=["房产", "楼市", "租房", "买房", "装修", "家居", "公积金"]),
            ContentCategory("senior", "银龄专题", description="适老化专题内容合集",
                          keywords=["老年", "养老", "退休", "适老", "长辈", "长者", "银龄"]),
            
            # 健康养生子类
            ContentCategory("health_nutrition", "营养饮食", parent_id="health",
                          keywords=["营养", "饮食", "食谱", "减肥", "增重", "维生素", "蛋白质"]),
            ContentCategory("health_exercise", "运动健身", parent_id="health",
                          keywords=["运动", "健身", "跑步", "瑜伽", "游泳", "器械", "有氧"]),
            ContentCategory("health_mental", "心理健康", parent_id="health",
                          keywords=["心理", "情绪", "压力", "焦虑", "抑郁", "冥想", "放松"]),
            ContentCategory("health_chronic", "慢病管理", parent_id="health",
                          keywords=["高血压", "糖尿病", "高血脂", "冠心病", "痛风", "慢阻肺", "用药"]),
            ContentCategory("health_tcm", "中医养生", parent_id="health",
                          keywords=["中医", "经络", "艾灸", "拔罐", "刮痧", "穴位", "体质"]),
            ContentCategory("health_rehab", "康复训练", parent_id="health",
                          keywords=["康复", "理疗", "拉伸", "关节", "平衡", "肌力", "术后"]),
            ContentCategory("health_senior_diet", "低盐低糖饮食", parent_id="health",
                          keywords=["低盐", "低糖", "控油", "清淡", "食谱", "三高", "肾病"]),
            
            # 娱乐休闲子类
            ContentCategory("entertainment_music", "音乐", parent_id="entertainment",
                          keywords=["音乐", "歌曲", "歌手", "演唱会", "乐器", "古典", "流行"]),
            ContentCategory("entertainment_movie", "影视", parent_id="entertainment",
                          keywords=["电影", "电视剧", "综艺", "演员", "导演", "影院", "网剧"]),
            ContentCategory("entertainment_game", "游戏", parent_id="entertainment",
                          keywords=["游戏", "手游", "端游", "电竞", "攻略", "装备", "升级"]),
            ContentCategory("ent_opera", "戏曲曲艺", parent_id="entertainment",
                          keywords=["戏曲", "京剧", "越剧", "黄梅戏", "评书", "曲艺", "戏台"]),
            ContentCategory("ent_classic", "怀旧金曲", parent_id="entertainment",
                          keywords=["怀旧", "老歌", "邓丽君", "经典", "时代曲", "红歌", "合唱"]),
            ContentCategory("ent_square_dance", "广场舞", parent_id="entertainment",
                          keywords=["广场舞", "舞曲", "舞步", "编舞", "健身操", "练习", "队形"]),
            ContentCategory("ent_taichi", "太极与养生功", parent_id="entertainment",
                          keywords=["太极", "八段锦", "五禽戏", "气功", "养生功", "呼吸", "站桩"]),
            ContentCategory("ent_gardening", "园艺花草", parent_id="entertainment",
                          keywords=["园艺", "花卉", "养花", "多肉", "修剪", "家庭菜园", "土壤"]),

            # 新闻资讯子类
            ContentCategory("news_domestic", "国内新闻", parent_id="news",
                          keywords=["国内", "本地", "省", "市", "县", "政策", "民生"]),
            ContentCategory("news_international", "国际新闻", parent_id="news",
                          keywords=["国际", "全球", "外交", "联合国", "欧美", "亚洲", "非洲"]),
            ContentCategory("news_finance", "财经新闻", parent_id="news",
                          keywords=["财经", "经济", "股市", "外汇", "通胀", "就业", "贸易"]),
            ContentCategory("news_technology", "科技新闻", parent_id="news",
                          keywords=["科技", "互联网", "AI", "芯片", "航天", "数码", "创新"]),
            ContentCategory("news_sports", "体育新闻", parent_id="news",
                          keywords=["体育", "足球", "篮球", "奥运", "世界杯", "联赛", "决赛"]),

            # 生活服务子类（适老）
            ContentCategory("life_pension", "养老金与社保", parent_id="lifestyle",
                          keywords=["养老金", "社保", "医保", "退休", "缴费", "待遇", "政策"]),
            ContentCategory("life_medicare", "医疗报销", parent_id="lifestyle",
                          keywords=["报销", "挂号", "门诊", "住院", "慢病卡", "药店", "处方"]),
            ContentCategory("life_transport", "出行与老年卡", parent_id="lifestyle",
                          keywords=["公交卡", "老年卡", "地铁", "办卡", "年检", "优待", "路线"]),
            ContentCategory("life_community", "社区与活动", parent_id="lifestyle",
                          keywords=["社区", "老年大学", "活动", "兴趣班", "合唱团", "志愿"]),
            ContentCategory("life_weather", "天气与防灾", parent_id="lifestyle",
                          keywords=["天气", "雨雪", "台风", "降温", "三伏", "三九", "提醒"]),

            # 科技与安全（适老）
            ContentCategory("tech_phone", "智能手机使用", parent_id="technology",
                          keywords=["手机", "设置", "大字", "语音助手", "微信", "相册", "网课"]),
            ContentCategory("tech_antifraud", "防诈骗提醒", parent_id="technology",
                          keywords=["诈骗", "银行卡", "验证码", "投资", "刷单", "冒充", "反诈"]),

            # 财经（适老）
            ContentCategory("finance_pension", "养老理财", parent_id="finance",
                          keywords=["理财", "国债", "存款", "年金", "收益", "风险", "稳健"]),
            ContentCategory("finance_subsidy", "福利补贴", parent_id="finance",
                          keywords=["补贴", "津贴", "优待", "高龄", "独居", "低保", "申领"]),

            # 文化历史（适老）
            ContentCategory("culture_calligraphy", "书法与绘画", parent_id="culture",
                          keywords=["书法", "篆隶楷行草", "笔法", "国画", "山水", "花鸟", "临摹"]),
            ContentCategory("culture_history", "历史与人文", parent_id="culture",
                          keywords=["历史", "朝代", "名人", "考古", "人文", "典故", "故事"]),
            ContentCategory("culture_radio", "广播电台与评书", parent_id="culture",
                          keywords=["广播", "评书", "电台", "相声", "老电台", "故事会", "连播"]),
        ]
        
        for category in default_categories:
            self.add_category(category)
    
    def add_category(self, category: ContentCategory):
        """添加分类"""
        self.categories[category.category_id] = category
        if category.parent_id:
            self.subcategories[category.parent_id].append(category.category_id)
        
        # 更新关键词索引
        for keyword in category.keywords:
            self.keyword_index[keyword].append(category.category_id)
        
        debug_print(f"[分类管理] 添加分类: {category.name} (ID: {category.category_id})")

    def _build_text_index(self):
        """基于分类名称与关键词构建TF-IDF索引，用于本地语义匹配。"""
        try:
            docs: List[str] = []
            ids: List[str] = []
            for cid, cat in self.categories.items():
                text = f"{cat.name} " + " ".join(cat.keywords or [])
                docs.append(text)
                ids.append(cid)
            if not docs:
                return
            # 使用jieba分词进行中文分词
            def _tokenize(text: str) -> List[str]:
                try:
                    return list(jieba.cut(text))
                except Exception:
                    return text.split()
            self._tfidf = TfidfVectorizer(tokenizer=_tokenize, max_features=3000)
            self._cat_matrix = self._tfidf.fit_transform(docs)
            self._cat_ids_order = ids
            debug_print(f"[分类管理] 构建本地TF-IDF索引完成，条目: {len(ids)}")
        except Exception as e:
            debug_print(f"[分类管理] 构建文本索引异常: {e}")

    def match_text_to_categories(self, text: str, topk: int = 5) -> List[Tuple[str, float]]:
        """使用TF-IDF余弦相似度，将自由文本匹配到分类列表。"""
        try:
            if not text or not self._tfidf or self._cat_matrix is None:
                return []
            vec = self._tfidf.transform([text])
            sims = cosine_similarity(vec, self._cat_matrix)[0]
            scored = []
            for idx, sim in enumerate(sims):
                cid = self._cat_ids_order[idx]
                cat = self.categories.get(cid)
                if not cat:
                    continue
                # 引入类别权重
                scored.append((cid, float(sim) * float(cat.weight)))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:topk]
        except Exception:
            return []
    
    def get_category(self, category_id: str) -> Optional[ContentCategory]:
        """获取分类信息"""
        return self.categories.get(category_id)
    
    def get_subcategories(self, parent_id: str) -> List[ContentCategory]:
        """获取子分类列表"""
        subcategory_ids = self.subcategories.get(parent_id, [])
        return [self.categories[cid] for cid in subcategory_ids if cid in self.categories]
    
    def find_categories_by_keywords(self, keywords: List[str]) -> List[Tuple[str, float]]:
        """根据关键词查找相关分类"""
        category_scores = defaultdict(float)

        if not keywords:
            return []

        # 统一小写，去空格
        norm_keywords = [str(k).strip().lower() for k in keywords if str(k).strip()]

        # 同义词/归一化映射（输入词 -> 归一标签）
        normalize_map = {
            "健康生活": ["健康", "养生", "健康养生"],
            "传统文化": ["文化", "历史", "戏曲", "书法"],
            "社区活动": ["社区", "活动", "社区活动"],
            "养老服务": ["养老", "养老金", "养老政策"],
        }

        # 1) 精确命中：使用倒排索引
        for keyword in norm_keywords:
            if keyword in self.keyword_index:
                for category_id in self.keyword_index[keyword]:
                    category = self.categories.get(category_id)
                    if category:
                        keyword_count = category.keywords.count(keyword)
                        category_scores[category_id] += max(1, keyword_count) * category.weight

        # 2) 同义词扩展
        expanded = []
        for nk in norm_keywords:
            for canon, alts in normalize_map.items():
                if nk == canon or nk in alts:
                    expanded.extend(alts)
        for keyword in expanded:
            if keyword in self.keyword_index:
                for category_id in self.keyword_index[keyword]:
                    category = self.categories.get(category_id)
                    if category:
                        category_scores[category_id] += 0.75 * category.weight

        # 3) 模糊匹配：子串包含（输入词包含分类关键词或相反）
        if not category_scores:
            for nk in norm_keywords:
                for cid, category in self.categories.items():
                    for ck in category.keywords:
                        ck_l = ck.lower()
                        if nk in ck_l or ck_l in nk:
                            category_scores[cid] += 0.5 * category.weight
                            break

        # 4) 若仍为空：名称模糊（输入词与分类名/父名相似）
        if not category_scores:
            for nk in norm_keywords:
                for cid, category in self.categories.items():
                    name_l = category.name.lower()
                    if nk in name_l or name_l in nk:
                        category_scores[cid] += 0.4 * category.weight

        # 5) 若仍命中较弱：启用本地TF-IDF模糊匹配增强
        if not category_scores:
            try:
                joined = " ".join(norm_keywords)
                tfidf_hits = self.match_text_to_categories(joined, topk=5)
                for cid, sc in tfidf_hits:
                    category_scores[cid] += max(0.35, sc)  # 给出基础分，避免为0
            except Exception:
                pass

        return sorted(category_scores.items(), key=lambda x: x[1], reverse=True)


class UserPreferenceAnalyzer:
    """用户偏好分析器"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._chinese_tokenizer,
            max_features=1000,
            stop_words=None
        )
        self.preference_models: Dict[str, Any] = {}
    
    def _chinese_tokenizer(self, text: str) -> List[str]:
        """中文分词器"""
        return list(jieba.cut(text))
    
    def analyze_user_input(self, user_input: str, user_id: str, 
                          category_manager: ContentCategoryManager) -> Dict[str, Any]:
        """分析用户输入，提取偏好信息"""
        try:
            # 提取关键词
            keywords = jieba.analyse.extract_tags(user_input, topK=10, withWeight=True)
            keyword_list = [kw for kw, _ in keywords]
            
            # 查找相关分类
            related_categories = category_manager.find_categories_by_keywords(keyword_list)
            
            # 分析情感倾向
            sentiment_score = self._analyze_sentiment(user_input)
            
            # 分析兴趣强度
            interest_intensity = self._analyze_interest_intensity(user_input)
            
            result = {
                "keywords": keyword_list,
                "related_categories": related_categories[:5],  # 取前5个最相关的
                "sentiment_score": sentiment_score,
                "interest_intensity": interest_intensity,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            debug_print(f"[偏好分析] 用户 {user_id} 输入分析完成: {len(keyword_list)} 个关键词")
            return result
            
        except Exception as e:
            debug_print(f"[偏好分析] 分析用户输入异常: {e}")
            return {"keywords": [], "related_categories": [], "sentiment_score": 0.5, 
                   "interest_intensity": 0.5, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    
    def _analyze_sentiment(self, text: str) -> float:
        """简单的情感分析"""
        positive_words = ["喜欢", "爱", "好", "棒", "赞", "不错", "满意", "开心", "高兴", "兴奋"]
        negative_words = ["讨厌", "恨", "差", "烂", "糟", "不好", "不满", "难过", "生气", "失望"]
        
        positive_count = sum(1 for word in positive_words if word in text)
        negative_count = sum(1 for word in negative_words if word in text)
        
        total_words = positive_count + negative_count
        if total_words == 0:
            return 0.5  # 中性
        
        return positive_count / total_words
    
    def _analyze_interest_intensity(self, text: str) -> float:
        """分析兴趣强度"""
        intensity_words = ["非常", "特别", "超级", "极其", "很", "太", "真的", "确实"]
        intensity_count = sum(1 for word in intensity_words if word in text)
        
        # 基于强度词汇数量和文本长度计算
        text_length = len(text)
        if text_length == 0:
            return 0.5
        
        base_intensity = min(intensity_count * 0.2, 1.0)
        length_factor = min(text_length / 50, 1.0)  # 文本越长，兴趣可能越强
        
        return min(base_intensity + length_factor * 0.3, 1.0)
    
    def update_user_preference(self, user_id: str, analysis_result: Dict[str, Any], 
                              category_manager: ContentCategoryManager) -> List[UserPreference]:
        """更新用户偏好"""
        try:
            user_data = get_user_data(user_id) or {}
            preferences = user_data.get("recommendation_preferences", {})
            
            updated_preferences = []
            timestamp = analysis_result["timestamp"]
            
            # 优先使用相关分类；若为空则用 content_categories/news_topics 兜底映射到分类
            related = list(analysis_result.get("related_categories", []))
            if not related:
                fallback_names: List[str] = []
                fallback_names.extend(analysis_result.get("content_categories", []) or [])
                fallback_names.extend(analysis_result.get("news_topics", []) or [])
                mapped: Dict[str, float] = {}
                for name in fallback_names:
                    name_s = str(name).strip()
                    if not name_s:
                        continue
                    hits = category_manager.find_categories_by_keywords([name_s])
                    for cid, sc in hits[:2]:  # 每个名称取前2个，减少噪声
                        mapped[cid] = max(mapped.get(cid, 0.0), sc)
                if mapped:
                    related = sorted(mapped.items(), key=lambda x: x[1], reverse=True)[:5]
            
            for category_id, score in related:
                # 计算偏好分数
                base_score = score / 10.0  # 归一化到0-1
                sentiment_factor = analysis_result["sentiment_score"]
                interest_intensity = analysis_result["interest_intensity"]
                
                final_score = min(base_score * sentiment_factor * interest_intensity, 1.0)
                
                # 更新或创建偏好记录
                if category_id in preferences:
                    pref = preferences[category_id]
                    # 使用加权平均更新分数
                    old_score = pref["preference_score"]
                    old_count = pref["interaction_count"]
                    new_score = (old_score * old_count + final_score) / (old_count + 1)
                    
                    preferences[category_id].update({
                        "preference_score": new_score,
                        "interaction_count": old_count + 1,
                        "last_interaction": timestamp,
                        "updated_at": timestamp
                    })
                else:
                    preferences[category_id] = {
                        "preference_score": final_score,
                        "interaction_count": 1,
                        "last_interaction": timestamp,
                        "created_at": timestamp,
                        "updated_at": timestamp,
                        "keywords": analysis_result["keywords"]
                    }
                
                updated_preferences.append(UserPreference(
                    user_id=user_id,
                    category_id=category_id,
                    preference_score=preferences[category_id]["preference_score"],
                    interaction_count=preferences[category_id]["interaction_count"],
                    last_interaction=timestamp,
                    keywords=preferences[category_id].get("keywords", []),
                    created_at=preferences[category_id].get("created_at", timestamp),
                    updated_at=timestamp
                ))
            
            # 保存更新后的偏好
            user_data["recommendation_preferences"] = preferences
            save_user_data(user_id, user_data)
            
            debug_print(f"[偏好更新] 用户 {user_id} 偏好已更新，涉及 {len(updated_preferences)} 个分类")
            return updated_preferences
            
        except Exception as e:
            debug_print(f"[偏好更新] 更新用户偏好异常: {e}")
            return []


class RecommendationAlgorithm:
    """推荐算法实现"""
    
    def __init__(self, category_manager: ContentCategoryManager):
        self.category_manager = category_manager
        self.correlation_matrix: Dict[str, Dict[str, float]] = defaultdict(dict)
        self._build_correlation_matrix()
    
    def _build_correlation_matrix(self):
        """构建分类关联矩阵（算法1）"""
        try:
            # 基于分类的关键词重叠度计算关联性
            categories = list(self.category_manager.categories.keys())
            
            for cat1 in categories:
                for cat2 in categories:
                    if cat1 != cat2:
                        correlation = self._calculate_category_correlation(cat1, cat2)
                        self.correlation_matrix[cat1][cat2] = correlation
            
            debug_print(f"[关联算法] 分类关联矩阵构建完成，包含 {len(categories)} 个分类")
            
        except Exception as e:
            debug_print(f"[关联算法] 构建关联矩阵异常: {e}")
    
    def _calculate_category_correlation(self, cat1_id: str, cat2_id: str) -> float:
        """计算两个分类之间的关联度"""
        cat1 = self.category_manager.get_category(cat1_id)
        cat2 = self.category_manager.get_category(cat2_id)
        
        if not cat1 or not cat2:
            return 0.0
        
        # 基于关键词重叠度计算
        keywords1 = set(cat1.keywords)
        keywords2 = set(cat2.keywords)
        
        if not keywords1 or not keywords2:
            return 0.0
        
        intersection = len(keywords1.intersection(keywords2))
        union = len(keywords1.union(keywords2))
        
        jaccard_similarity = intersection / union if union > 0 else 0.0
        
        # 考虑权重因素
        weight_factor = (cat1.weight + cat2.weight) / 2
        
        return jaccard_similarity * weight_factor
    
    def algorithm1_correlation_recommendation(self, user_preferences: List[UserPreference], user_id: str = None) -> List[Tuple[str, float]]:
        """算法1：基于分类关联性的推荐"""
        try:
            if not user_preferences:
                return []
            
            # 获取用户不喜欢的分类
            disliked_categories = set()
            if user_id:
                from core.redis_utils import get_user_data
                user_data = get_user_data(user_id) or {}
                disliked_categories = set(user_data.get("disliked_categories", {}).keys())
            
            # 获取用户偏好的分类
            preferred_categories = [pref.category_id for pref in user_preferences 
                                  if pref.preference_score > 0.3]
            
            if not preferred_categories:
                return []
            
            # 计算其他分类的推荐分数
            recommendation_scores = defaultdict(float)
            
            for pref_cat in preferred_categories:
                if pref_cat in self.correlation_matrix:
                    for other_cat, correlation in self.correlation_matrix[pref_cat].items():
                        # 跳过用户不喜欢的分类
                        if other_cat in disliked_categories:
                            continue
                        if other_cat not in preferred_categories:
                            # 找到用户对该偏好分类的偏好分数
                            user_pref_score = next((p.preference_score for p in user_preferences 
                                                  if p.category_id == pref_cat), 0.5)
                            recommendation_scores[other_cat] += correlation * user_pref_score
            
            # 按分数排序
            sorted_recommendations = sorted(recommendation_scores.items(), 
                                          key=lambda x: x[1], reverse=True)
            
            debug_print(f"[算法1] 基于关联性生成了 {len(sorted_recommendations)} 个推荐，过滤了 {len(disliked_categories)} 个不喜欢的分类")
            return sorted_recommendations[:10]  # 返回前10个推荐
            
        except Exception as e:
            debug_print(f"[算法1] 关联性推荐异常: {e}")
            return []
    
    def algorithm2_preference_recommendation(self, user_preferences: List[UserPreference], 
                                           user_input: str = "", user_id: str = None) -> List[Tuple[str, float]]:
        """算法2：基于用户偏好和当前输入的推荐"""
        try:
            if not user_preferences:
                return []
            
            # 获取用户不喜欢的分类
            disliked_categories = set()
            if user_id:
                from core.redis_utils import get_user_data
                user_data = get_user_data(user_id) or {}
                disliked_categories = set(user_data.get("disliked_categories", {}).keys())
            
            # 按偏好分数排序
            sorted_preferences = sorted(user_preferences, 
                                      key=lambda x: x.preference_score, reverse=True)
            
            recommendation_scores = defaultdict(float)
            
            # 基于历史偏好推荐
            for pref in sorted_preferences:
                if pref.preference_score > 0.2:  # 只考虑有一定偏好的分类
                    # 跳过用户不喜欢的分类
                    if pref.category_id in disliked_categories:
                        continue
                    # 直接推荐用户偏好的分类
                    recommendation_scores[pref.category_id] = pref.preference_score
                    
                    # 推荐相关的子分类
                    subcategories = self.category_manager.get_subcategories(pref.category_id)
                    for subcat in subcategories:
                        if subcat.category_id not in recommendation_scores and subcat.category_id not in disliked_categories:
                            recommendation_scores[subcat.category_id] = pref.preference_score * 0.8
            
            # 如果提供了当前输入，基于输入内容调整推荐
            if user_input:
                from jieba import analyse
                input_keywords = analyse.extract_tags(user_input, topK=5)
                
                # 检查输入关键词是否包含用户不喜欢的内容
                skip_keyword_matching = False
                if user_id:
                    from core.redis_utils import get_user_data
                    user_data = get_user_data(user_id) or {}
                    disliked_keywords = [item["keyword"] for item in user_data.get("disliked_keywords", [])]
                    disliked_set = set(disliked_keywords)
                    if any(keyword in disliked_set for keyword in input_keywords):
                        debug_print(f"[算法2] 输入包含用户不喜欢的关键词，跳过关键词匹配")
                        skip_keyword_matching = True
                
                if not skip_keyword_matching:
                    for keyword in input_keywords:
                        # 查找包含该关键词的分类
                        for cat_id, category in self.category_manager.categories.items():
                            if keyword in category.keywords and cat_id not in disliked_categories:
                                # 基于关键词匹配度调整分数
                                keyword_count = category.keywords.count(keyword)
                                boost = keyword_count * 0.1
                                recommendation_scores[cat_id] += boost
            
            # 按分数排序
            sorted_recommendations = sorted(recommendation_scores.items(), 
                                          key=lambda x: x[1], reverse=True)
            
            debug_print(f"[算法2] 基于偏好生成了 {len(sorted_recommendations)} 个推荐，过滤了 {len(disliked_categories)} 个不喜欢的分类")
            return sorted_recommendations[:10]  # 返回前10个推荐
            
        except Exception as e:
            debug_print(f"[算法2] 偏好推荐异常: {e}")
            return []


class ProactiveRecommendationSystem:
    """主动推荐系统主类"""
    
    def __init__(self):
        self.category_manager = ContentCategoryManager()
        self.preference_analyzer = UserPreferenceAnalyzer()
        self.recommendation_algorithm = RecommendationAlgorithm(self.category_manager)
        self.recommendation_direction = {}  # 主动推荐方向
        self.content_library: Dict[str, List[RecommendationItem]] = defaultdict(list)
        self.llm_client = MultiModelClient()  # 大模型客户端
        self._load_sample_content()

        # 数学化偏好引擎无需额外初始化，使用按需读写

        # 老人用户默认热点话题（用于冷启动）
        self._senior_seed_topics: List[Dict[str, Any]] = [
            {
                "type": "chat_topic",
                "category_id": "culture",
                "category_name": "文化历史",
                "title": self._make_declarative_title("怀旧经典"),
                "intro": self._to_declarative("回顾老电影与经典老歌，唤起温暖的时代记忆。"),
                "keywords": ["怀旧", "老歌", "经典"]
            },
            {
                "type": "chat_topic",
                "category_id": "ent_taichi",
                "category_name": "太极与养生功",
                "title": self._make_declarative_title("太极与养生"),
                "intro": self._to_declarative("介绍太极与八段锦的基本要领，分享适合日常养生的小方法。"),
                "keywords": ["太极", "八段锦", "养生"]
            },
            {
                "type": "chat_topic",
                "category_id": "life_pension",
                "category_name": "养老金与社保",
                "title": self._make_declarative_title("老年福利指南"),
                "intro": self._to_declarative("梳理常见的养老金与社保政策，提供贴近日常的实用提示。"),
                "keywords": ["养老金", "社保", "政策"]
            },
            {
                "type": "chat_topic",
                "category_id": "tech_antifraud",
                "category_name": "防诈骗提醒",
                "title": self._make_declarative_title("安全防骗常识"),
                "intro": self._to_declarative("普及常见电信与网络诈骗手法，提示实用的防范要点。"),
                "keywords": ["反诈", "来电", "验证码"]
            },
            {
                "type": "chat_topic",
                "category_id": "health_tcm",
                "category_name": "中医养生",
                "title": self._make_declarative_title("四季中医养生"),
                "intro": self._to_declarative("结合节气介绍饮食起居要点，强调循序渐进与适量运动。"),
                "keywords": ["中医", "节气", "饮食"]
            },
        ]

    # ================== 冷启动：初始化老人热点话题 ==================
    def seed_user_senior_topics(self, user_id: str, force: bool = False) -> bool:
        """为老人用户进行冷启动：注入一组默认热点话题，并轻度提升相关分类偏好。
        返回是否执行了种子注入。"""
        try:
            user_data = get_user_data(user_id) or {}
            if user_data.get("seeded_senior_topics") and not force:
                return False

            # 记录推荐上下文（首要/次要）与历史
            seeds = self._senior_seed_topics[:]
            if not seeds:
                return False
            first = seeds[0]
            second = seeds[1] if len(seeds) > 1 else {}

            ctx = {
                "primary_recommendation": f"首要推荐: {first.get('intro','')}",
                "secondary_recommendation": f"次要推荐: {(second.get('intro','') if second else '')}" if second else None,
            }
            user_data["recommendation_context"] = ctx

            history = user_data.get("recommendation_history", [])
            history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "recommendations": seeds,
                "count": len(seeds)
            })
            user_data["recommendation_history"] = history[-20:]

            # 用数学化偏好引擎为相关分类注入温和正反馈
            for s in seeds:
                cid = s.get("category_id", "")
                if cid:
                    self._math_register_event(user_id, cid, liked=True, intensity=0.6)

            # 标记已注入
            user_data["seeded_senior_topics"] = True
            save_user_data(user_id, user_data)
            debug_print(f"[冷启动] 用户 {user_id} 已注入老人热点种子话题 {len(seeds)} 条")
            return True
        except Exception as e:
            debug_print(f"[冷启动] 注入种子话题异常: {e}")
            return False

    # ============== 话题互动统计（计数 + EWMA） ==============
    def _get_topic_engagement(self, user_id: str) -> Dict[str, Any]:
        user_data = get_user_data(user_id) or {}
        te = user_data.get("topic_engagement", {})
        if not isinstance(te, dict):
            te = {}
        return te

    def _save_topic_engagement(self, user_id: str, te: Dict[str, Any]):
        user_data = get_user_data(user_id) or {}
        user_data["topic_engagement"] = te
        save_user_data(user_id, user_data)

    def record_topic_interaction(self, user_id: str, topic_key: str, category_id: str = "", strength: float = 0.7, liked: Optional[bool] = None):
        """记录一次话题互动：增加次数，并用与数学偏好相同半衰期规则更新EWMA，同时（可选）同步到分类的数学偏好。"""
        try:
            if not topic_key:
                return
            import time as _t
            ts = int(_t.time())
            te = self._get_topic_engagement(user_id)
            st = te.get(topic_key, {"count": 0, "ewma": 0.0, "last_ts": ts})
            st["count"] = int(st.get("count", 0)) + 1

            last_ts = int(st.get("last_ts", ts))
            dt = max(0, ts - last_ts)
            half_life = 6 * 3600
            decay = 0.5 ** (dt / half_life) if half_life > 0 else 1.0
            old_ewma = float(st.get("ewma", 0.0))
            new_ewma = old_ewma * decay + float(max(0.0, min(1.0, strength))) * (1.0 - decay)
            st.update({"ewma": new_ewma, "last_ts": ts})
            te[topic_key] = st
            self._save_topic_engagement(user_id, te)

            # 同步到分类的数学偏好（若提供category_id）
            if category_id:
                self._math_register_event(user_id, category_id, liked=liked, intensity=strength)

            debug_print(f"[互动] 用户 {user_id} 话题 '{topic_key}' 次数={st['count']} ewma={new_ewma:.3f}")
        except Exception as e:
            debug_print(f"[互动] 记录话题互动异常: {e}")

    
    def _load_sample_content(self):
        """加载示例内容库"""
        sample_content = [
            # 健康养生内容
            RecommendationItem("health_001", "春季养生小贴士", 
                             "春季是养生的好时节，要注意饮食清淡，多运动...", 
                             "health", "health_nutrition", 
                             ["春季", "养生", "饮食", "运动"]),
            RecommendationItem("health_002", "瑜伽入门指南", 
                             "瑜伽是一种很好的身心锻炼方式，适合各个年龄段...", 
                             "health", "health_exercise", 
                             ["瑜伽", "运动", "健身", "放松"]),
            RecommendationItem("health_003", "缓解压力的方法", 
                             "现代人生活压力大，学会缓解压力很重要...", 
                             "health", "health_mental", 
                             ["压力", "心理", "放松", "冥想"]),
            
            # 娱乐休闲内容
            RecommendationItem("ent_001", "2024年热门音乐推荐", 
                             "今年有哪些好听的歌曲值得推荐...", 
                             "entertainment", "entertainment_music", 
                             ["音乐", "歌曲", "推荐", "热门"]),
            RecommendationItem("ent_002", "经典电影回顾", 
                             "回顾一些经典电影，感受电影的魅力...", 
                             "entertainment", "entertainment_movie", 
                             ["电影", "经典", "回顾", "影视"]),
            
            # 学习教育内容
            RecommendationItem("edu_001", "Python编程入门", 
                             "Python是一门易学易用的编程语言...", 
                             "education", None, 
                             ["Python", "编程", "学习", "入门"]),
            RecommendationItem("edu_002", "英语学习技巧", 
                             "分享一些实用的英语学习方法...", 
                             "education", None, 
                             ["英语", "学习", "技巧", "方法"]),
        ]
        
        for item in sample_content:
            self.content_library[item.category_id].append(item)
        
        debug_print(f"[内容库] 加载了 {len(sample_content)} 个示例内容")

    # ================= 数学化偏好与方向引擎 =================
    def _get_math_pref_state(self, user_id: str) -> Dict[str, Any]:
        user_data = get_user_data(user_id) or {}
        math_pref = user_data.get("math_pref", {})
        if not isinstance(math_pref, dict):
            math_pref = {}
        return math_pref

    def _save_math_pref_state(self, user_id: str, math_pref: Dict[str, Any]):
        user_data = get_user_data(user_id) or {}
        user_data["math_pref"] = math_pref
        save_user_data(user_id, user_data)

    def _math_register_event(self, user_id: str, category_id: str, liked: Optional[bool], intensity: float, now_ts: Optional[int] = None):
        try:
            if not category_id:
                return
            import time as _t
            ts = int(_t.time()) if now_ts is None else int(now_ts)
            math_pref = self._get_math_pref_state(user_id)
            st = math_pref.get(category_id, {"alpha": 1.0, "beta": 1.0, "ewma": 0.0, "last_ts": ts, "momentum": 0.0})
            if liked is True:
                st["alpha"] = float(st.get("alpha", 1.0)) + 1.0
            elif liked is False:
                st["beta"] = float(st.get("beta", 1.0)) + 1.0
            last_ts = int(st.get("last_ts", ts))
            dt = max(0, ts - last_ts)
            half_life = 6 * 3600
            decay = 0.5 ** (dt / half_life) if half_life > 0 else 1.0
            old_ewma = float(st.get("ewma", 0.0))
            new_ewma = old_ewma * decay + float(max(0.0, min(1.0, intensity))) * (1.0 - decay)
            momentum = 0.7 * float(st.get("momentum", 0.0)) + 0.3 * (new_ewma - old_ewma)
            st.update({"ewma": new_ewma, "last_ts": ts, "momentum": momentum})
            math_pref[category_id] = st
            self._save_math_pref_state(user_id, math_pref)
        except Exception as e:
            debug_print(f"[数学偏好] 事件注册异常: {e}")

    def _math_pref_score(self, alpha: float, beta: float, ewma: float, momentum: float) -> float:
        try:
            a, b, c = 0.5, 0.4, 0.1
            mean = alpha / (alpha + beta) if (alpha + beta) > 0 else 0.5
            score = a * mean + b * ewma + c * momentum
            return float(max(0.0, min(1.0, score)))
        except Exception:
            return 0.0

    def _math_sample_score(self, alpha: float, beta: float, rng: random.Random) -> float:
        try:
            return float(rng.betavariate(max(1e-3, alpha), max(1e-3, beta)))
        except Exception:
            return 0.5

    def _compute_recommendation_direction_math(self, user_id: str) -> Dict[str, Any]:
        try:
            math_pref = self._get_math_pref_state(user_id)
            if not math_pref:
                return {}
            rng = random.Random(user_id.__hash__())
            scored: List[Tuple[str, float]] = []
            for cid, st in math_pref.items():
                alpha = float(st.get("alpha", 1.0))
                beta = float(st.get("beta", 1.0))
                ewma = float(st.get("ewma", 0.0))
                momentum = float(st.get("momentum", 0.0))
                base = self._math_pref_score(alpha, beta, ewma, momentum)
                explore = self._math_sample_score(alpha, beta, rng)
                final = 0.8 * base + 0.2 * explore
                scored.append((cid, final))
            scored.sort(key=lambda x: x[1], reverse=True)
            top = scored[:5]
            kws: List[str] = []
            for cid, _ in top:
                cat = self.category_manager.get_category(cid)
                if cat and cat.keywords:
                    kws.extend(cat.keywords[:2])
            seen = set()
            kws_unique = []
            for k in kws:
                if k not in seen:
                    seen.add(k)
                    kws_unique.append(k)
            return {
                "preferred_categories": [cid for cid, _ in top],
                "keywords": kws_unique[:8],
                "scored": top,
            }
        except Exception as e:
            debug_print(f"[数学方向] 计算异常: {e}")
            return {}
    
    async def process_user_input(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """处理用户输入，学习偏好并生成推荐（非阻塞，带超时保护）"""
        try:
            debug_print(f"[推荐系统] 开始处理用户输入: {user_input[:50]}...")
            # 0. 负向偏好检测：自然语言表达的不喜欢/讨厌 → 先记录为不喜欢
            try:
                if self._is_negative_statement(user_input):
                    # 从输入中提取关键词作为不喜欢关键词
                    neg_kws = self._extract_keywords_from_input(user_input)[:5]
                    if neg_kws:
                        self._mark_disliked_keywords(user_id, neg_kws)
                    # 映射输入到分类，记为不喜欢分类（top1）
                    mapped = self.category_manager.match_text_to_categories(user_input, topk=1) or []
                    if mapped:
                        self._mark_disliked_category(user_id, mapped[0][0], reason=user_input)
                    debug_print(f"[不喜欢检测] 已从输入中记录不喜欢: kws={neg_kws} cat={(mapped[0][0] if mapped else '')}")
            except Exception:
                pass
            # 1. 偏好分析（带超时）
            try:
                enhanced_analysis = await asyncio.wait_for(
                    self._enhanced_preference_analysis(user_input, user_id), timeout=30.0
                )
                debug_print(f"[推荐系统] 偏好分析完成")
            except Exception as e:
                debug_print(f"[推荐系统] 偏好分析异常: {e}，使用基础分析")
                enhanced_analysis = self.preference_analyzer.analyze_user_input(
                    user_input, user_id, self.category_manager
                )
            # 1.1 过滤不喜欢关键词，避免进入后续提示与方向
            try:
                ud = get_user_data(user_id) or {}
                disliked_kw_set = {it.get("keyword", "") for it in ud.get("disliked_keywords", [])}
                if disliked_kw_set:
                    kws = [k for k in (enhanced_analysis.get("keywords", []) or []) if k not in disliked_kw_set]
                    ints = [i for i in (enhanced_analysis.get("interests", []) or []) if i not in disliked_kw_set]
                    enhanced_analysis["keywords"] = kws[:10]
                    enhanced_analysis["interests"] = ints[:10]
            except Exception:
                pass
            # 1.1 LLM 辅助：若相关分类为空，用大模型做语义对齐填充
            try:
                if not enhanced_analysis.get("related_categories"):
                    llm_pairs = await self._llm_map_keywords_to_categories(
                        enhanced_analysis.get("keywords", [])
                    )
                    if llm_pairs:
                        enhanced_analysis["related_categories"] = llm_pairs[:5]
            except Exception:
                pass
            
            # 2. 更新用户偏好
            try:
                updated_preferences = self.preference_analyzer.update_user_preference(
                    user_id, enhanced_analysis, self.category_manager
                )
                debug_print(f"[推荐系统] 偏好更新完成: {len(updated_preferences)} 个")
                # 将偏好更新写入数学化偏好引擎（以related_categories的分数与情感/强度为依据）
                try:
                    rel = enhanced_analysis.get("related_categories", [])
                    sentiment = float(enhanced_analysis.get("sentiment_score", 0.5))
                    intensity = float(enhanced_analysis.get("interest_intensity", 0.5))
                    base_intensity = max(0.0, min(1.0, 0.5 * sentiment + 0.5 * intensity))
                    for cid, sc in rel[:5]:
                        liked = True if sentiment >= 0.5 else None
                        # 将分析结果以一次事件注册到数学引擎：强度与相似度合成
                        self._math_register_event(user_id, cid, liked, intensity=max(base_intensity, min(1.0, sc / 10.0)))
                except Exception:
                    pass
            except Exception as e:
                debug_print(f"[推荐系统] 更新偏好异常: {e}")
                updated_preferences = []
            
            # 3. 生成推荐（带超时）
            try:
                recommendations = await asyncio.wait_for(
                    self.generate_recommendations(user_id, user_input), timeout=20.0
                )
                debug_print(f"[推荐系统] 推荐生成完成: {len(recommendations)} 个")
            except Exception as e:
                debug_print(f"[推荐系统] 推荐生成异常: {e}")
                recommendations = []
            
            # 3.1 LLM 兜底：若推荐过少，用大模型生成 chat_topic 填充
            try:
                if len(recommendations) < 1:
                    user_data = get_user_data(user_id) or {}
                    direction = user_data.get("recommendation_direction", {})
                    topics = await self._llm_generate_chat_topics(
                        direction.get("keywords", []), direction.get("preferred_categories", []), user_id
                    )
                    # 赋予低权重，并合并
                    for t in topics:
                        t.update({"score": 0.1, "algorithm": "llm_fallback", "reason": "LLM兜底生成"})
                        if t.get("intro"):
                            t["intro"] = self._to_declarative(t["intro"])
                    recommendations.extend(topics)
            except Exception:
                pass
            
            # 4. 更新主动推荐方向
            try:
                # 使用数学化方向作为主来源，合并关键词
                math_dir = self._compute_recommendation_direction_math(user_id) or {}
                merged = {
                    "user_id": user_id,
                    "last_analysis": enhanced_analysis,
                    "current_recommendations": recommendations,
                    "preferred_categories": (math_dir.get("preferred_categories") or enhanced_analysis.get("related_categories", [])),
                    "keywords": list({*(math_dir.get("keywords", []) or []), * (enhanced_analysis.get("keywords", []) or [])}),
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                self.recommendation_direction[user_id] = merged
                user_data = get_user_data(user_id) or {}
                user_data["recommendation_direction"] = merged
                save_user_data(user_id, user_data)
                debug_print(f"[推荐系统] 推荐方向更新完成")
            except Exception as e:
                debug_print(f"[推荐系统] 更新推荐方向异常: {e}")
            
            result = {
                "user_input": user_input,
                "analysis_result": enhanced_analysis,
                "updated_preferences": len(updated_preferences),
                "recommendations": recommendations,
                "recommendation_direction": self.recommendation_direction.get(user_id, {}),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            return result
        except Exception as e:
            debug_print(f"[推荐系统] 处理用户输入异常: {e}")
            debug_print(f"[推荐系统] 异常堆栈:\n{traceback.format_exc()}")
            return {"error": str(e)}

    async def get_active_recommendations(self, user_id: str, user_input: str = "") -> List[Dict[str, Any]]:
        """获取主动推荐内容（基于用户输入生成推荐）"""
        debug_print(f"[主动推荐] 开始生成主动推荐 - 用户: {user_id}")
        debug_print(f"[主动推荐] 用户输入: {user_input}")
        try:
            user_data = get_user_data(user_id) or {}
            direction = user_data.get("recommendation_direction", {})
            preferences = user_data.get("recommendation_preferences", {})
            
            recommendations: List[Dict[str, Any]] = []
            # 1. 基于用户输入生成聊天话题推荐
            debug_print(f"[主动推荐] 步骤1: 基于用户输入生成聊天话题推荐...")
            try:
                chat_topics = await asyncio.wait_for(
                    self._generate_chat_topic_recommendations(user_id, direction, preferences, user_input), timeout=15.0
                )
                recommendations.extend(chat_topics)
                debug_print(f"[主动推荐] 聊天话题生成完成: {len(chat_topics)} 个")
                debug_print(f"[主动推荐] 聊天话题: {chat_topics}")
            except Exception as e:
                debug_print(f"[主动推荐] 聊天话题生成异常: {e}")
            
            # 2. 新闻已停用
            debug_print(f"[主动推荐] 步骤2: 已按需求停用新闻推荐")
            
            # 3. 若偏少，用 LLM 兜底生成话题
            if len(recommendations) < 1:
                try:
                    topics = await self._llm_generate_chat_topics(
                        direction.get("keywords", []), direction.get("preferred_categories", []), user_id
                    )
                    for t in topics:
                        t.update({"score": 0.1, "algorithm": "llm_fallback", "reason": "LLM兜底生成"})
                        if t.get("intro"):
                            t["intro"] = self._to_declarative(t["intro"])
                    recommendations.extend(topics)
                    debug_print(f"[主动推荐] LLM兜底生成: {len(topics)} 个")
                except Exception as e:
                    debug_print(f"[主动推荐] LLM兜底异常: {e}")

            # 4. 去重与连贯性调整
            recommendations = self._enforce_continuity_and_dedup(user_id, recommendations)
            debug_print(f"[主动推荐] 去重与连贯性调整: {recommendations} 个")
            # 5. 截断最多3条
            if len(recommendations) > 3:
                recommendations = recommendations[:3]
         
            # 6. 推荐上下文处理已移至 ai_service_server.py 中的统一方法
            # 这里不再需要重复的上下文处理代码
            
            return recommendations
        except Exception as e:
            debug_print(f"[主动推荐] 获取主动推荐异常: {e}")
            debug_print(f"[主动推荐] 异常堆栈:\n{traceback.format_exc()}")
            return []

    async def _enhanced_preference_analysis(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """使用大模型进行增强的偏好分析"""
        debug_print(f"[大模型分析] 开始增强偏好分析 - 用户: {user_id}")
        debug_print(f"[大模型分析] 用户输入: {user_input}")
        
        try:
            # 获取用户历史偏好
            user_data = get_user_data(user_id) or {}
            existing_preferences = user_data.get("recommendation_preferences", {})
            existing_keywords = []
            for pref in existing_preferences.values():
                existing_keywords.extend(pref.get("keywords", []))
            
            debug_print(f"[大模型分析] 历史偏好关键词: {existing_keywords[:10] if existing_keywords else '无'}")
            debug_print(f"[大模型分析] 历史偏好分类数: {len(existing_preferences)}")
            
            # 获取用户历史不喜欢的内容
            disliked_categories = user_data.get("disliked_categories", {})
            disliked_keywords = user_data.get("disliked_keywords", [])
            disliked_topics = user_data.get("disliked_topics", [])
            
            # 构建大模型分析提示
            prompt = f"""
            作为一个智能推荐系统，请分析用户的输入并提取偏好信息，包括喜欢的和不喜欢的内容。

            用户输入："{user_input}"

            用户历史偏好关键词：{existing_keywords[:10] if existing_keywords else "无"}
            用户历史不喜欢分类：{list(disliked_categories.keys())[:5] if disliked_categories else "无"}
            用户历史不喜欢关键词：{[item['keyword'] for item in disliked_keywords[-10:]] if disliked_keywords else "无"}
            用户历史不喜欢主题：{disliked_topics[:5] if disliked_topics else "无"}

            请分析并返回JSON格式的结果：
            {{
                "keywords": ["提取的关键词1", "关键词2", ...],
                "interests": ["兴趣领域1", "领域2", ...],
                "sentiment": 0.8,  // 情感分数 0-1
                "intensity": 0.7,  // 兴趣强度 0-1
                "news_topics": ["新闻主题1", "主题2", ...],  // 适合新闻推荐的主题
                "content_categories": ["内容分类1", "分类2", ...],  // 适合内容推荐的分类
                "age_group": "senior",  // 年龄组：senior/middle/young
                "preference_type": "health",  // 偏好类型：health/entertainment/education/lifestyle/technology/news
                "disliked_keywords": ["不喜欢的关键词1", "关键词2", ...],  // 从输入中识别的不喜欢关键词
                "disliked_categories": ["分类1", "分类2", ...],  // 从输入中识别的不喜欢分类
                "disliked_topics": ["主题1", "主题2", ...],  // 从输入中识别的不喜欢主题
                "preference_changes": {{  // 偏好变化
                    "liked_to_disliked": ["从喜欢变不喜欢的关键词/分类"],  // 之前喜欢现在不喜欢
                    "disliked_to_liked": ["从不喜欢变喜欢的关键词/分类"]   // 之前不喜欢现在喜欢
                }}
            }}

            请确保：
            1. keywords 保留明确的主题或内容的词，不包括“情绪性语气词”或“无意义对话碎片”
            2. content_categories 仅在输入与以下固定分类体系之一产生明显关联时填写，否则保持为空。
            分类体系包括：健康养生、娱乐休闲、学习教育、生活服务、科技数码、新闻资讯、体育运动、财经金融、文化历史、汽车出行、房产家居、银龄专题。
            3. 分析要准确且适合老年人用户
            """

            debug_print(f"[大模型分析] 构建提示完成，长度: {len(prompt)} 字符")
            
            # 调用大模型进行分析
            messages = [{"role": "user", "content": prompt}]
            debug_print(f"[大模型分析] 调用大模型进行分析...")
            data = await self._chat_json_try_models(
                models=["gpt-4.1-mini", "doubao"], messages=messages, temperature=0.3, max_tokens=1000, timeout=300
            )
            if data is None:
                debug_print(f"[大模型分析] 解析失败，回退基础分析")
                analysis_result = self.preference_analyzer.analyze_user_input(
                    user_input, user_id, self.category_manager
                )
            else:
                analysis_result = data
            
            # 基于大模型结果查找相关分类
            all_keywords = analysis_result.get("keywords", []) + analysis_result.get("interests", [])
            debug_print(f"[大模型分析] 合并关键词: {all_keywords}")
            related_categories = self.category_manager.find_categories_by_keywords(all_keywords)
            debug_print(f"[大模型分析] 找到相关分类: {len(related_categories)} 个")
            
            # 处理不喜欢的内容
            disliked_keywords = analysis_result.get("disliked_keywords", [])
            disliked_categories = analysis_result.get("disliked_categories", [])
            disliked_topics = analysis_result.get("disliked_topics", [])
            preference_changes = analysis_result.get("preference_changes", {})
            
            # 更新用户不喜欢的内容
            if disliked_keywords:
                self._mark_disliked_keywords(user_id, disliked_keywords)
            if disliked_categories:
                for category in disliked_categories:
                    self._mark_disliked_category(user_id, category, "用户明确表示不喜欢")
            if disliked_topics:
                for topic in disliked_topics:
                    self._mark_disliked_topic(user_id, topic)
            
            # 处理偏好变化
            self._process_preference_changes(user_id, preference_changes)
            
            # 合并结果
            enhanced_result = {
                "keywords": analysis_result.get("keywords", []),
                "interests": analysis_result.get("interests", []),
                "related_categories": related_categories[:5],
                "sentiment_score": analysis_result.get("sentiment", 0.5),
                "interest_intensity": analysis_result.get("intensity", 0.5),
                "news_topics": analysis_result.get("news_topics", []),
                "content_categories": analysis_result.get("content_categories", []),
                "age_group": analysis_result.get("age_group", "senior"),
                "preference_type": analysis_result.get("preference_type", "general"),
                "disliked_keywords": disliked_keywords,
                "disliked_categories": disliked_categories,
                "disliked_topics": disliked_topics,
                "preference_changes": preference_changes,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "llm_enhanced": True
            }
            
            debug_print(f"[大模型分析] 增强分析结果:")
            debug_print(f"  - 关键词: {enhanced_result['keywords']}")
            debug_print(f"  - 兴趣领域: {enhanced_result['interests']}")
            debug_print(f"  - 情感分数: {enhanced_result['sentiment_score']:.3f}")
            debug_print(f"  - 兴趣强度: {enhanced_result['interest_intensity']:.3f}")
            debug_print(f"  - 新闻主题: {enhanced_result['news_topics']}")
            debug_print(f"  - 内容分类: {enhanced_result['content_categories']}")
            debug_print(f"  - 年龄组: {enhanced_result['age_group']}")
            debug_print(f"  - 偏好类型: {enhanced_result['preference_type']}")
            debug_print(f"  - 不喜欢关键词: {enhanced_result['disliked_keywords']}")
            debug_print(f"  - 不喜欢分类: {enhanced_result['disliked_categories']}")
            debug_print(f"  - 不喜欢主题: {enhanced_result['disliked_topics']}")
            debug_print(f"  - 偏好变化: {enhanced_result['preference_changes']}")
            debug_print(f"  - 相关分类: {len(enhanced_result['related_categories'])} 个")
            
            return enhanced_result
            
        except Exception as e:
            debug_print(f"[大模型分析] 增强分析异常: {e}")
            debug_print(f"[大模型分析] :\n{traceback.format_exc()}")
            # 回退到基础分析
            return self.preference_analyzer.analyze_user_input(
                user_input, user_id, self.category_manager
            )
    
    async def generate_recommendations(self, user_id: str, user_input: str = "") -> List[Dict[str, Any]]:
        """生成推荐内容"""
        try:
            # 获取用户偏好
            user_data = get_user_data(user_id) or {}
            preferences_data = user_data.get("recommendation_preferences", {})
            
            # 转换为UserPreference对象列表
            user_preferences = []
            for cat_id, pref_data in preferences_data.items():
                user_preferences.append(UserPreference(
                    user_id=user_id,
                    category_id=cat_id,
                    preference_score=pref_data.get("preference_score", 0.0),
                    interaction_count=pref_data.get("interaction_count", 0),
                    last_interaction=pref_data.get("last_interaction", ""),
                    keywords=pref_data.get("keywords", [])
                ))
            
            # 使用两种算法生成推荐
            algo1_recommendations = self.recommendation_algorithm.algorithm1_correlation_recommendation(
                user_preferences, user_id
            )
            algo2_recommendations = self.recommendation_algorithm.algorithm2_preference_recommendation(
                user_preferences, user_input, user_id
            )
            
            # 合并推荐结果
            all_recommendations = {}
            
            # 添加算法1的推荐
            for cat_id, score in algo1_recommendations:
                all_recommendations[cat_id] = {
                    "score": score,
                    "algorithm": "correlation",
                    "reason": "基于分类关联性推荐"
                }
            
            # 添加算法2的推荐，如果已存在则取较高分数
            for cat_id, score in algo2_recommendations:
                if cat_id in all_recommendations:
                    if score > all_recommendations[cat_id]["score"]:
                        all_recommendations[cat_id] = {
                            "score": score,
                            "algorithm": "preference",
                            "reason": "基于用户偏好推荐"
                        }
                else:
                    all_recommendations[cat_id] = {
                        "score": score,
                        "algorithm": "preference",
                        "reason": "基于用户偏好推荐"
                    }
            
            # Fallback：若两种算法均未产生候选，则从用户偏好或关键词兜底生成1条聊天话题
            if not all_recommendations:
                # 从偏好中找分数最高的分类
                top_cat_id = None
                top_score = 0.0
                for cat_id, pref in preferences_data.items():
                    sc = float(pref.get("preference_score", 0))
                    if sc > top_score:
                        top_score = sc
                        top_cat_id = cat_id
                if top_cat_id:
                    all_recommendations[top_cat_id] = {
                        "score": max(0.1, top_score),
                        "algorithm": "fallback",
                        "reason": "基于偏好兜底生成"
                    }
                else:
                    # 再退一步：根据用户的推荐方向关键词造一个"兴趣话题"占位
                    user_direction = (get_user_data(user_id) or {}).get("recommendation_direction", {})
                    kws = user_direction.get("keywords", [])
                    if kws:
                        pseudo_cat_id = f"topic_{kws[0]}"
                        all_recommendations[pseudo_cat_id] = {
                            "score": 0.1,
                            "algorithm": "fallback",
                            "reason": "基于关键词兜底生成"
                        }

            # 生成具体的推荐内容
            recommendations = []
            for cat_id, rec_data in sorted(all_recommendations.items(), 
                                         key=lambda x: x[1]["score"], reverse=True)[:5]:
                category = self.category_manager.get_category(cat_id)
                if category:
                    # 从内容库中获取相关内容
                    content_items = self.content_library.get(cat_id, [])
                    if content_items:
                        # 选择最相关的内容
                        selected_item = content_items[0]  # 简化选择逻辑
                        recommendations.append({
                            "category_id": cat_id,
                            "category_name": category.name,
                            "content": {
                                "title": selected_item.title,
                                "content": selected_item.content,
                                "keywords": selected_item.keywords
                            },
                            "score": rec_data["score"],
                            "algorithm": rec_data["algorithm"],
                            "reason": rec_data["reason"]
                        })
                    else:
                        # 无内容库数据时，回退为聊天话题型推荐
                        intro_hint = ""
                        if category.keywords:
                            intro_hint = category.keywords[0]
                        title_text, intro_text = self._varied_declarative(category.name, intro_hint)
                        recommendations.append({
                            "type": "chat_topic",
                            "category_id": cat_id,
                            "category_name": category.name,
                            "title": self._make_declarative_title(title_text),
                            "intro": self._to_declarative(intro_text),
                            "reason": "根据偏好分类生成的聊天话题",
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })
                else:
                    # 未知分类（如关键词兜底造的临时topic），直接输出聊天话题
                    title = f"聊聊{kws[0] if 'kws' in locals() and kws else '最近的兴趣'}"
                    intro_text = f"有空我们可以聊聊{(kws[0] if 'kws' in locals() and kws else '您最近关注的事')}。"
                    intro_text = self._to_declarative(intro_text)
                    recommendations.append({
                        "type": "chat_topic",
                        "category_id": cat_id,
                        "category_name": cat_id,
                        "title": title,
                        "intro": intro_text,
                        "score": rec_data["score"],
                        "algorithm": rec_data["algorithm"],
                        "reason": rec_data["reason"]
                    })

            return recommendations
            
        except Exception as e:
            debug_print(f"[推荐系统] 生成推荐异常: {e}")
            return []

    
    def _mark_disliked_topic(self, user_id: str, topic: str):
        """记录用户不喜欢的主题"""
        user_data = get_user_data(user_id) or {}
        disliked_topics = user_data.get("disliked_topics", [])
        if topic not in disliked_topics:
            disliked_topics.append(topic)
        # 仅保留最近50个不喜欢的话题
        disliked_topics = disliked_topics[-20:]
        user_data["disliked_topics"] = disliked_topics
        save_user_data(user_id, user_data)
        debug_print(f"[用户反馈] 用户 {user_id} 不喜欢主题: {topic}")
    
    def _mark_disliked_category(self, user_id: str, category_id: str, reason: str = ""):
        """记录用户不喜欢的分类"""
        user_data = get_user_data(user_id) or {}
        disliked_categories = user_data.get("disliked_categories", {})
        
        disliked_categories[category_id] = {
            "category_id": category_id,
            "category_name": self.category_manager.get_category(category_id).name if self.category_manager.get_category(category_id) else category_id,
            "reason": reason,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dislike_count": disliked_categories.get(category_id, {}).get("dislike_count", 0) + 1
        }
        
        user_data["disliked_categories"] = disliked_categories
        save_user_data(user_id, user_data)
        debug_print(f"[用户反馈] 用户 {user_id} 不喜欢分类: {category_id} - {reason}")
    
    def _has_disliked_category(self, user_id: str, category_id: str) -> bool:
        """检查用户是否不喜欢某个分类"""
        user_data = get_user_data(user_id) or {}
        disliked_categories = user_data.get("disliked_categories", {})
        return category_id in disliked_categories
    
    def _get_disliked_categories(self, user_id: str) -> List[str]:
        """获取用户不喜欢的分类列表"""
        user_data = get_user_data(user_id) or {}
        disliked_categories = user_data.get("disliked_categories", {})
        return list(disliked_categories.keys())
    
    def _mark_disliked_keywords(self, user_id: str, keywords: List[str]):
        """记录用户不喜欢的关键词"""
        user_data = get_user_data(user_id) or {}
        disliked_keywords = user_data.get("disliked_keywords", [])
        
        for keyword in keywords:
            if keyword not in disliked_keywords:
                disliked_keywords.append({
                    "keyword": keyword,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
        
        # 仅保留最近100个不喜欢的关键词
        disliked_keywords = disliked_keywords[-40:]
        user_data["disliked_keywords"] = disliked_keywords
        save_user_data(user_id, user_data)
        debug_print(f"[用户反馈] 用户 {user_id} 不喜欢关键词: {keywords}")
    
    def _has_disliked_keywords(self, user_id: str, keywords: List[str]) -> bool:
        """检查关键词是否包含用户不喜欢的内容"""
        user_data = get_user_data(user_id) or {}
        disliked_keywords = user_data.get("disliked_keywords", [])
        disliked_set = {item["keyword"] for item in disliked_keywords}
        
        for keyword in keywords:
            if keyword in disliked_set:
                return True
        return False
    
    def _has_disliked_topic(self, user_id: str, topic: str) -> bool:
        """检查用户是否不喜欢某个主题"""
        user_data = get_user_data(user_id) or {}
        disliked_topics = set(user_data.get("disliked_topics", []))
        return topic in disliked_topics
    
    def _process_preference_changes(self, user_id: str, preference_changes: Dict[str, List[str]]):
        """处理用户偏好变化"""
        if not preference_changes:
            return
            
        debug_print(f"[偏好变化] 开始处理用户偏好变化 - 用户: {user_id}")
        
        # 处理从喜欢变不喜欢的内容
        liked_to_disliked = preference_changes.get("liked_to_disliked", [])
        for item in liked_to_disliked:
            debug_print(f"[偏好变化] 从喜欢变不喜欢: {item}")
            self._add_to_disliked(user_id, item)
        
        # 处理从不喜欢变喜欢的内容
        disliked_to_liked = preference_changes.get("disliked_to_liked", [])
        for item in disliked_to_liked:
            debug_print(f"[偏好变化] 从不喜欢变喜欢: {item}")
            self._remove_from_disliked(user_id, item)
        
        debug_print(f"[偏好变化] 偏好变化处理完成")
    
    def _add_to_disliked(self, user_id: str, item: str):
        """智能添加到不喜欢列表"""
        user_data = get_user_data(user_id) or {}
        
        # 尝试识别项目类型并添加到相应的不喜欢列表
        # 检查是否是分类ID（通常包含数字或特定格式）
        if self.category_manager.get_category(item):
            self._mark_disliked_category(user_id, item, "用户偏好变化")
            debug_print(f"[偏好变化] 添加不喜欢分类: {item}")
        else:
            # 检查是否是主题（通常比较长或包含特定词汇）
            if len(item) > 3 and any(keyword in item.lower() for keyword in ['新闻', '健康', '娱乐', '教育', '生活', '科技']):
                self._mark_disliked_topic(user_id, item)
                debug_print(f"[偏好变化] 添加不喜欢主题: {item}")
            else:
                # 默认为关键词
                self._mark_disliked_keywords(user_id, [item])
                debug_print(f"[偏好变化] 添加不喜欢关键词: {item}")
    
    def _remove_from_disliked(self, user_id: str, item: str):
        """从不喜欢列表中移除某个项目"""
        user_data = get_user_data(user_id) or {}
        
        # 从不喜欢关键词中移除
        disliked_keywords = user_data.get("disliked_keywords", [])
        disliked_keywords = [kw for kw in disliked_keywords if kw.get("keyword") != item]
        user_data["disliked_keywords"] = disliked_keywords
        
        # 从不喜欢分类中移除
        disliked_categories = user_data.get("disliked_categories", {})
        if item in disliked_categories:
            del disliked_categories[item]
        user_data["disliked_categories"] = disliked_categories
        
        # 从不喜欢主题中移除
        disliked_topics = user_data.get("disliked_topics", [])
        if item in disliked_topics:
            disliked_topics.remove(item)
        user_data["disliked_topics"] = disliked_topics
        
        save_user_data(user_id, user_data)
        debug_print(f"[偏好变化] 从不喜欢列表中移除: {item}")
    
    def get_user_dislike_summary(self, user_id: str) -> Dict[str, Any]:
        """获取用户不喜欢内容的统计信息"""
        user_data = get_user_data(user_id) or {}
        
        disliked_categories = user_data.get("disliked_categories", {})
        disliked_keywords = user_data.get("disliked_keywords", [])
        disliked_topics = user_data.get("disliked_topics", [])
        
        return {
            "disliked_categories_count": len(disliked_categories),
            "disliked_keywords_count": len(disliked_keywords),
            "disliked_topics_count": len(disliked_topics),
            "disliked_categories": list(disliked_categories.keys()),
            "disliked_keywords": [kw["keyword"] for kw in disliked_keywords],
            "disliked_topics": disliked_topics,
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    
    def _record_user_feedback(self, user_id: str, feedback_type: str, content: str, rating: int = None):
        """记录用户反馈"""
        user_data = get_user_data(user_id) or {}
        feedback_history = user_data.get("user_feedback", [])
        
        feedback_record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type": feedback_type,  # "like", "dislike", "rating", "comment"
            "content": content,
            "rating": rating,  # 1-5分评分
            "user_id": user_id
        }
        
        feedback_history.append(feedback_record)
        # 只保留最近100条反馈
        feedback_history = feedback_history[-100:]
        user_data["user_feedback"] = feedback_history
        save_user_data(user_id, user_data)
        
        debug_print(f"[用户反馈] 记录反馈: {feedback_type} - {content[:50]}...")
    
    def _update_preference_based_on_feedback(self, user_id: str, category_id: str, feedback_type: str):
        """根据用户反馈更新偏好分数"""
        debug_print(f"[偏好更新] 开始处理用户反馈 - 用户: {user_id}, 分类: {category_id}, 反馈类型: {feedback_type}")
        
        user_data = get_user_data(user_id) or {}
        preferences = user_data.get("recommendation_preferences", {})
        
        if category_id in preferences:
            pref = preferences[category_id]
            current_score = pref["preference_score"]
            current_count = pref.get("interaction_count", 0)
            
            debug_print(f"[偏好更新] 当前状态 - 分数: {current_score:.3f}, 交互次数: {current_count}")
            
            if feedback_type == "like":
                # 喜欢：增加偏好分数
                new_score = min(current_score + 0.1, 1.0)
                debug_print(f"[偏好更新] 喜欢反馈 - 分数增加: {current_score:.3f} -> {new_score:.3f} (+0.1)")
            elif feedback_type == "dislike":
                # 不喜欢：减少偏好分数
                new_score = max(current_score - 0.2, 0.0)
                debug_print(f"[偏好更新] 不喜欢反馈 - 分数减少: {current_score:.3f} -> {new_score:.3f} (-0.2)")
            else:
                debug_print(f"[偏好更新] 未知反馈类型: {feedback_type}")
                return
            
            # 更新偏好分数和趋势
            preferences[category_id].update({
                "preference_score": new_score,
                "interaction_count": current_count + 1,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
            # 记录趋势变化
            self._record_preference_trend(user_id, category_id, current_score, new_score, feedback_type)
            
            user_data["recommendation_preferences"] = preferences
            save_user_data(user_id, user_data)
            
            debug_print(f"[偏好更新] 更新完成 - 用户 {user_id} 分类 {category_id} 偏好分数: {current_score:.3f} -> {new_score:.3f}")
        else:
            debug_print(f"[偏好更新] 分类 {category_id} 不存在于用户偏好中")
    
    def _record_preference_trend(self, user_id: str, category_id: str, old_score: float, new_score: float, feedback_type: str):
        """记录偏好趋势变化"""
        try:
            user_data = get_user_data(user_id) or {}
            trends = user_data.get("preference_trends", {})
            
            if category_id not in trends:
                trends[category_id] = {
                    "trend_history": [],
                    "trend_score": 0.0,  # 趋势分数 (-1.0 到 1.0)
                    "change_count": 0,
                    "last_change": ""
                }
            
            # 计算变化量
            change = new_score - old_score
            trend_entry = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "old_score": old_score,
                "new_score": new_score,
                "change": change,
                "feedback_type": feedback_type
            }
            
            # 添加到趋势历史
            trends[category_id]["trend_history"].append(trend_entry)
            trends[category_id]["change_count"] += 1
            trends[category_id]["last_change"] = trend_entry["timestamp"]
            
            # 只保留最近20条趋势记录
            if len(trends[category_id]["trend_history"]) > 20:
                trends[category_id]["trend_history"] = trends[category_id]["trend_history"][-20:]
            
            # 计算趋势分数（基于最近5次变化）
            recent_changes = trends[category_id]["trend_history"][-5:]
            if recent_changes:
                total_change = sum(entry["change"] for entry in recent_changes)
                trend_score = total_change / len(recent_changes)  # 平均变化量
                trends[category_id]["trend_score"] = max(-1.0, min(1.0, trend_score))
            
            user_data["preference_trends"] = trends
            save_user_data(user_id, user_data)
            
            debug_print(f"[趋势记录] 分类 {category_id} 趋势更新 - 变化: {change:+.3f}, 趋势分数: {trends[category_id]['trend_score']:.3f}")
            
        except Exception as e:
            debug_print(f"[趋势记录] 记录趋势异常: {e}")
    
    def _get_trend_weight(self, user_id: str, category_id: str) -> float:
        """获取基于趋势的权重调整"""
        try:
            user_data = get_user_data(user_id) or {}
            trends = user_data.get("preference_trends", {})
            
            if category_id not in trends:
                return 1.0  # 默认权重
            
            trend_score = trends[category_id].get("trend_score", 0.0)
            change_count = trends[category_id].get("change_count", 0)
            
            # 趋势权重计算：
            # 1. 基础趋势分数影响 (-0.5 到 +0.5)
            # 2. 变化频率影响 (变化越多，权重调整越大)
            # 3. 最近变化影响 (最近的变化权重更高)
            
            trend_weight = 1.0 + (trend_score * 0.5)  # 趋势分数影响
            
            # 变化频率影响
            if change_count > 5:
                frequency_factor = min(0.3, change_count * 0.02)  # 最多增加30%
                trend_weight += frequency_factor
            
            # 最近变化影响
            recent_changes = trends[category_id].get("trend_history", [])[-3:]
            if recent_changes:
                recent_trend = sum(entry["change"] for entry in recent_changes) / len(recent_changes)
                recent_factor = recent_trend * 0.2  # 最近变化影响
                trend_weight += recent_factor
            
            # 限制权重范围
            final_weight = max(0.5, min(2.0, trend_weight))
            
            debug_print(f"[趋势权重] 分类 {category_id} - 趋势分数: {trend_score:.3f}, 变化次数: {change_count}, 最终权重: {final_weight:.3f}")
            
            return final_weight
            
        except Exception as e:
            debug_print(f"[趋势权重] 获取趋势权重异常: {e}")
            return 1.0

    
    def _update_recommendation_direction(self, user_id: str, analysis_result: Dict[str, Any], 
                                       recommendations: List[Dict[str, Any]]):
        """更新主动推荐方向"""
        try:
            direction = {
                "user_id": user_id,
                "last_analysis": analysis_result,
                "current_recommendations": recommendations,
                "preferred_categories": [rec["category_id"] for rec in recommendations[:3]],
                "keywords": analysis_result.get("keywords", []),
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            self.recommendation_direction[user_id] = direction
            
            # 保存到用户数据
            user_data = get_user_data(user_id) or {}
            user_data["recommendation_direction"] = direction
            #debug_print(f"\n\n\n\n\n[推荐方向] 用户 {user_id} 推荐方向: {direction}")
            save_user_data(user_id, user_data)
            
            debug_print(f"[推荐方向] 用户 {user_id} 推荐方向已更新")
            
        except Exception as e:
            debug_print(f"[推荐方向] 更新推荐方向异常: {e}")
    
    async def _generate_chat_topic_recommendations(self, user_id: str, direction: Dict[str, Any], preferences: Dict[str, Any], user_input: str = "") -> List[Dict[str, Any]]:
        """生成聊天话题推荐（基于用户偏好和输入）"""
        debug_print(f"[聊天话题] 开始生成聊天话题 - 用户: {user_id}")
        debug_print(f"[聊天话题] 用户输入: {user_input}")
        
        try:
            # 提取用户偏好信息
            keywords = direction.get("keywords", [])
            preferred_categories = direction.get("preferred_categories", [])
            
            # 基于用户输入提取关键词
            if user_input:
                input_keywords = self._extract_keywords_from_input(user_input)
                keywords = list(set(keywords + input_keywords))  # 合并历史关键词和输入关键词
                debug_print(f"[聊天话题] 从用户输入提取关键词: {input_keywords}")
            # 过滤不喜欢关键词，减少干扰
            user_data = get_user_data(user_id) or {}
            disliked_kw_set = {it.get("keyword", "") for it in user_data.get("disliked_keywords", [])}
            if disliked_kw_set:
                keywords = [k for k in keywords if k not in disliked_kw_set]

            # 若输入极短或无关键词，直接承接上一条上下文，避免LLM偏航
            short_input = (not user_input) or (len(user_input.strip()) < 2) or (not keywords)
            if short_input:
                user_data = get_user_data(user_id) or {}
                ctx = user_data.get("recommendation_context", {})
                primary_intro = ctx.get("primary_recommendation", "")
                secondary_intro = ctx.get("secondary_recommendation", "")
                topics: List[Dict[str, Any]] = []
                if primary_intro:
                    topics.append({
                        "type": "chat_topic",
                        "title": self._make_declarative_title("延续话题"),
                        "intro": self._to_declarative(primary_intro.replace("首要推荐: ", "").strip()),
                        "keywords": []
                    })
                if secondary_intro and len(topics) < 2:
                    topics.append({
                        "type": "chat_topic",
                        "title": self._make_declarative_title("延续补充"),
                        "intro": self._to_declarative(secondary_intro.replace("次要推荐: ", "").strip()),
                        "keywords": []
                    })
                if topics:
                    return topics
            
            debug_print(f"[聊天话题] 用户关键词: {keywords}")
            debug_print(f"[聊天话题] 偏好分类: {preferred_categories}")
            
            # 获取偏好分类的详细信息
            category_info = []
            for cat_id in preferred_categories[:3]:  # 取前3个偏好分类
                category = self.category_manager.get_category(cat_id)
                if category:
                    pref_data = preferences.get(cat_id, {})
                    # 获取趋势权重
                    trend_weight = self._get_trend_weight(user_id, cat_id)
                    
                    category_info.append({
                        "id": cat_id,
                        "name": category.name,
                        "score": pref_data.get("preference_score", 0),
                        "keywords": pref_data.get("keywords", []),
                        "trend_weight": trend_weight
                    })
                    
                    debug_print(f"[聊天话题] 分类 {category.name} - 分数: {pref_data.get('preference_score', 0):.3f}, 趋势权重: {trend_weight:.3f}")
            # 将本轮输入置顶，历史仅保留1-2条
            history = user_data.get("chat", [])[-2:]
            history.append({"role": "user", "content": user_input})
            history_recommendations = [item.get("recommendations", [])[0].get("intro", "") for item in user_data.get("recommendation_history", [])[-2:]]

            # 将本轮输入语义映射到分类，前置到偏好分类（去重）
            mapped_now = []
            try:
                mapped_now = [cid for cid, _ in (self.category_manager.match_text_to_categories(user_input, topk=3) or [])]
            except Exception:
                mapped_now = []
            if mapped_now:
                merged = []
                seen = set()
                for cid in mapped_now + (preferred_categories or []):
                    if cid and cid not in seen:
                        seen.add(cid)
                        merged.append(cid)
                preferred_categories = merged
            
            # 获取用户不喜欢的分类和关键词
            disliked_categories = self._get_disliked_categories(user_id)
            disliked_keywords = [item["keyword"] for item in user_data.get("disliked_keywords", [])]
            # 使用大模型生成聊天话题
            debug_print(f"[聊天话题] 构建大模型提示...")
            topic_prompt = f"""
                作为一个智能聊天助手，请以"本轮用户输入"为主生成2-3个适合引导语言大模型生成老人聊天的自然话题；历史信息仅作参考避免重复。
                本轮用户输入：{user_input}
                用户历史记录：{history}
                用户历史推荐：{history_recommendations}
                用户不喜欢的分类：{disliked_categories[:5] if disliked_categories else '无'}
                用户不喜欢的关键词：{disliked_keywords[:5] if disliked_keywords else '无'}
                用户偏好关键词：{keywords[:10]}
                用户偏好分类（含本轮匹配）：{[self.category_manager.get_category(cid).name if self.category_manager.get_category(cid) else cid for cid in preferred_categories[:3]]}
                分类详细信息：{[f"{cat['name']}(分数:{cat['score']:.2f},权重:{cat['trend_weight']:.2f})" for cat in category_info]}

                严格要求（非常重要）：
                1) 只输出用于引导模型生成当前轮内容的"推荐内容"，必须是陈述句，不得向用户提问。
                2) 标题与引导语均不得包含问号、反问或疑问语气词（如"吗/呢/是否/可否"等）。
                3) 引导语应为简洁自然的描述，旨在展开话题，而非征询用户。
                4) 内容要贴合老年人偏好，积极温和，避免敏感话题。
                5) 每个话题包含：标题（陈述式短语）、引导语（陈述句，20-40字）、相关关键词、分类名称。

                返回JSON格式（仅返回JSON）：
                {{
                    "topics": [
                        {{
                            "title": "陈述式话题标题（6-12字，不带问号）",
                            "intro": "用于生成内容的陈述性引导（20-40字，无问号）",
                            "keywords": ["相关关键词1", "关键词2"],
                            "category": "分类名称"
                        }}
                    ]
                }}
                """

            debug_print(f"[聊天话题] 调用大模型生成话题...{topic_prompt}")
            messages = [{"role": "user", "content": topic_prompt}]
            data = await self._chat_json_try_models(
                models=["gpt-4.1-mini", "doubao"], messages=messages, temperature=0.7, max_tokens=4096, timeout=20
            )
            debug_print(f"[聊天话题] 大模型生成话题: {data}")
            
            topics: List[Dict[str, Any]] = []
            arr: List[Dict[str, Any]] = []
            if isinstance(data, list):
                arr = data
            elif isinstance(data, dict) and isinstance(data.get("topics"), list):
                arr = data["topics"]
            for t in arr[:2]:
                title_raw = str(t.get("title", "")).strip()
                intro_raw = str(t.get("intro", "")).strip()
                kws = [w for w in (t.get("keywords", []) or []) if w not in disliked_kw_set][:3]
                # 将LLM输出映射到本地分类
                text_for_match = " ".join([title_raw, intro_raw] + [str(x) for x in kws if isinstance(x, str)])
                mapped = self.category_manager.match_text_to_categories(text_for_match, topk=1) or []
                cat_id = mapped[0][0] if mapped else ""
                cat_obj = self.category_manager.get_category(cat_id) if cat_id else None
                topics.append({
                    "type": "chat_topic",
                    "category_id": cat_id,
                    "category_name": (cat_obj.name if cat_obj else ""),
                    "title": self._make_declarative_title(title_raw),
                    "intro": self._to_declarative(intro_raw),
                    "keywords": kws
                })
            topics = [x for x in topics if x.get("title") and x.get("intro")]

            # 如仍为空，基于方向关键词构造陈述式兜底
            if not topics:
                kw = [k for k in (direction.get("keywords", []) or []) if isinstance(k, str)][:2]
                for k in kw:
                    topics.append({
                        "type": "chat_topic",
                        "title": self._make_declarative_title(k),
                        "intro": self._to_declarative(f"围绕{k}展开内容分享，结合日常经验与记忆。"),
                        "keywords": [k]
                    })
            return topics
        except Exception as e:
            debug_print(f"[聊天话题] 生成聊天话题异常: {e}")
            debug_print(f"[聊天话题] 异常堆栈:\n{traceback.format_exc()}")
            return []
    
    def _extract_keywords_from_input(self, user_input: str) -> List[str]:
        """从用户输入中提取关键词"""
        try:
            if not user_input:
                return []
            
            # 使用jieba分词提取关键词
            keywords = jieba.analyse.extract_tags(user_input, topK=5, withWeight=False)
            debug_print(f"[关键词提取] 从用户输入 '{user_input}' 提取关键词: {keywords}")
            return keywords
        except Exception as e:
            debug_print(f"[关键词提取] 提取关键词异常: {e}")
            return []

    def _is_negative_statement(self, text: str) -> bool:
        """判定是否为表达不喜欢/排斥的语句（用户级别判定，不做全局词库封禁）。"""
        try:
            if not isinstance(text, str):
                return False
            s = text.strip()
            if not s:
                return False
            # 简单负向触发词（可按需扩展）：
            negatives = ["不喜欢", "讨厌", "不想", "不要", "反感", "拒绝", "不爱", "不感兴趣"]
            return any(w in s for w in negatives)
        except Exception:
            return False
    
    def _generate_simple_chat_topics(self, keywords: List[str], category_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """生成简单的聊天话题（回退方案）"""
        topics = []
        
        # 基于关键词生成话题
        keyword_topics = {
            "健康": "分享近期的身体感受与养生做法，适度关注作息与饮食。",
            "太极": "介绍当天的太极练习与体会，可延展到呼吸与站桩。",
            "音乐": "推荐几首常听的歌曲与记忆中的旋律，轻松聊聊感受。",
            "天气": "围绕当下天气安排合适的小活动，如散步或室内整理。",
            "做饭": "描述今天的烹饪计划或拿手菜，交流口味与健康搭配。",
            "孙子": "展开与孙辈的近况交流，记录温馨瞬间与相处点滴。",
            "回忆": "梳理一段难忘经历，抓住人、事、地与感受作为线索。"
        }
        
        for keyword in keywords[:3]:
            if keyword in keyword_topics:
                topics.append({
                    "type": "chat_topic",
                    "title": self._make_declarative_title(f"{keyword}"),
                    "intro": self._to_declarative(keyword_topics[keyword]),
                    "keywords": [keyword],
                    "category": "闲聊",
                    "reason": "基于您的兴趣关键词",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
        
        return topics[:2]  # 最多返回2个话题
    
    
    
    
    
    
    def add_content(self, content_item: RecommendationItem):
        """添加内容到内容库"""
        self.content_library[content_item.category_id].append(content_item)
        debug_print(f"[内容库] 添加内容: {content_item.title}")
    
    def get_user_preference_summary(self, user_id: str) -> Dict[str, Any]:
        """获取用户偏好摘要"""
        try:
            user_data = get_user_data(user_id) or {}
            preferences = user_data.get("recommendation_preferences", {})
            direction = user_data.get("recommendation_direction", {})
            feedback_history = user_data.get("user_feedback", [])
            
            # 统计偏好信息
            total_interactions = sum(pref.get("interaction_count", 0) for pref in preferences.values())
            top_categories = sorted(preferences.items(), 
                                  key=lambda x: x[1].get("preference_score", 0), 
                                  reverse=True)[:5]
            
            # 获取不喜欢信息
            disliked_categories = user_data.get("disliked_categories", {})
            disliked_keywords = user_data.get("disliked_keywords", [])
            disliked_topics = user_data.get("disliked_topics", [])
            
            summary = {
                "user_id": user_id,
                "total_interactions": total_interactions,
                "top_categories": [
                    {
                        "category_id": cat_id,
                        "category_name": self.category_manager.get_category(cat_id).name if self.category_manager.get_category(cat_id) else cat_id,
                        "preference_score": pref_data.get("preference_score", 0),
                        "interaction_count": pref_data.get("interaction_count", 0)
                    }
                    for cat_id, pref_data in top_categories
                ],
                "disliked_categories": [
                    {
                        "category_id": cat_id,
                        "category_name": cat_data.get("category_name", cat_id),
                        "reason": cat_data.get("reason", ""),
                        "dislike_count": cat_data.get("dislike_count", 0),
                        "timestamp": cat_data.get("timestamp", "")
                    }
                    for cat_id, cat_data in disliked_categories.items()
                ],
                "disliked_keywords": [
                    {
                        "keyword": kw_data.get("keyword", ""),
                        "timestamp": kw_data.get("timestamp", "")
                    }
                    for kw_data in disliked_keywords[-10:]  # 最近10个
                ],
                "disliked_topics": disliked_topics[-10:],  # 最近10个不喜欢的话题
                "recommendation_direction": direction,
                "user_feedback": {
                    "total_feedback": len(feedback_history),
                    "recent_feedback": feedback_history[-5:] if feedback_history else []
                },
                "last_updated": max([pref.get("updated_at", "") for pref in preferences.values()], default="")
            }
            
            return summary
            
        except Exception as e:
            debug_print(f"[偏好摘要] 获取用户偏好摘要异常: {e}")
            return {"error": str(e)}
    
    def process_user_feedback(self, user_id: str, feedback_type: str, content: str, 
                            category_id: str = None, rating: int = None) -> Dict[str, Any]:
        """处理用户反馈"""
        try:
            # 记录用户反馈
            self._record_user_feedback(user_id, feedback_type, content, rating)
            
            # 如果提供了分类ID，更新偏好分数
            if category_id:
                self._update_preference_based_on_feedback(user_id, category_id, feedback_type)
            
            # 如果是不喜欢反馈，记录到不喜欢主题列表
            if feedback_type == "dislike" and content:
                # 直接使用内容作为主题
                self._mark_disliked_topic(user_id, content)
                
                # 如果提供了分类ID，记录不喜欢的分类
                if category_id:
                    self._mark_disliked_category(user_id, category_id, content)
                
                # 提取关键词并记录不喜欢的关键词
                from jieba import analyse
                keywords = analyse.extract_tags(content, topK=5)
                if keywords:
                    self._mark_disliked_keywords(user_id, keywords)
            
            return {
                "success": True,
                "message": f"用户反馈已记录: {feedback_type}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            debug_print(f"[用户反馈] 处理反馈异常: {e}")
            return {"success": False, "error": str(e)}
    
    def process_dislike_feedback(self, user_id: str, content: str, category_id: str = None, 
                               keywords: List[str] = None) -> Dict[str, Any]:
        """专门处理用户不喜欢反馈"""
        try:
            # 记录不喜欢反馈
            self._record_user_feedback(user_id, "dislike", content)
            
            # 记录不喜欢的主题
            self._mark_disliked_topic(user_id, content)
            
            # 记录不喜欢的分类
            if category_id:
                self._mark_disliked_category(user_id, category_id, content)
                # 数学化偏好：注册一次负反馈事件
                try:
                    self._math_register_event(user_id, category_id, liked=False, intensity=1.0)
                except Exception:
                    pass
            
            # 记录不喜欢的关键词
            if keywords:
                self._mark_disliked_keywords(user_id, keywords)
            else:
                # 如果没有提供关键词，从内容中提取
                from jieba import analyse
                extracted_keywords = analyse.extract_tags(content, topK=5)
                if extracted_keywords:
                    self._mark_disliked_keywords(user_id, extracted_keywords)
            
            # 更新偏好分数（降低相关分类的分数）
            if category_id:
                self._update_preference_based_on_feedback(user_id, category_id, "dislike")
            
            return {
                "success": True,
                "message": "用户不喜欢反馈已记录",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            debug_print(f"[不喜欢反馈] 处理异常: {e}")
            return {"success": False, "error": str(e)}

    # === LLM 辅助：关键词 → 分类 命中 ===
    async def _llm_map_keywords_to_categories(self, keywords: List[str]) -> List[Tuple[str, float]]:
        try:
            if not hasattr(self, "llm_client") or not keywords:
                return []
            # 组装精简的分类表，避免超长prompt
            cat_table = [
                {
                    "id": cid,
                    "name": cat.name,
                    "keywords": cat.keywords[:8],
                }
                for cid, cat in list(self.category_manager.categories.items())[:300]
            ]
            prompt = (
                "你是一个推荐系统的分类匹配器。请将用户的关键词映射到最相关的分类，输出JSON数组，"
                "每个元素包含category_id和score(0~1)。只输出JSON，不要解释。\n"
                f"用户关键词: {keywords[:10]}\n"
                f"分类表(部分): {cat_table}"
            )
            messages = [{"role": "user", "content": prompt}]
            data = await self._chat_json_try_models(
                models=["gpt-4.1-mini", "doubao"], messages=messages, temperature=0.2, max_tokens=800, timeout=20
            )
            pairs: List[Tuple[str, float]] = []
            try:
                if isinstance(data, list):
                    for item in data[:10]:
                        cid = str(item.get("category_id", "")).strip()
                        sc = float(item.get("score", 0))
                        if cid and cid in self.category_manager.categories:
                            pairs.append((cid, max(0.0, min(1.0, sc)) * 10.0))
            except Exception:
                return []
            return pairs
        except Exception:
            return []

    # === LLM 辅助：生成聊天话题 兜底 ===
    async def _llm_generate_chat_topics(self, direction_keywords: List[str], preferred_categories: List[str], user_id: str = None) -> List[Dict[str, Any]]:
        try:
            if not hasattr(self, "llm_client"):
                return []
            cats = [
                {
                    "id": cid,
                    "name": (self.category_manager.get_category(cid).name if self.category_manager.get_category(cid) else cid),
                }
                for cid in preferred_categories[:5]
            ]
            user_data = get_user_data(user_id) or {}
            history = user_data.get("short_chat", [])[-10:]
            history_recommendations = [item.get("intro", "") for item in user_data.get("recommendation_history", [])[-10:]]
            
            # 获取用户不喜欢的分类和关键词
            disliked_categories = self._get_disliked_categories(user_id)
            disliked_keywords = [item["keyword"] for item in user_data.get("disliked_keywords", [])]
            
            prompt = (
                "请基于给定的方向关键词与偏好分类历史对话和历史推荐，生成2条适合老年人、自然口语化的【陈述式内容引导】。"
                "每条包含title(≤12字)、intro(≤28字)、keywords(2~3个)。"
                "要求：标题与引导语均为陈述句，不得使用问号或疑问语气；用内容指令式表达（如'介绍…/分享…/讲讲…'）。"
                "避免用户不喜欢的分类和关键词。只输出JSON，不要解释。\n"
                f"方向关键词: {direction_keywords[:8]}\n"
                f"偏好分类: {cats}\n"
                f"历史对话: {history}\n"
                f"历史推荐: {history_recommendations}\n"
                f"用户不喜欢的分类: {disliked_categories[:5] if disliked_categories else '无'}\n"
                f"用户不喜欢的关键词: {disliked_keywords[:5] if disliked_keywords else '无'}\n"
                "输出格式示例（仅示例，务必返回有效JSON）：{\n\"topics\": [{\n\"title\": \"陈述式话题标题\",\n\"intro\": \"用于生成内容的陈述性引导\",\n\"keywords\": [\"相关关键词1\", \"关键词2\"],\n\"category\": \"分类名称\"\n}]}"
            )
            messages = [{"role": "user", "content": prompt}]
            resp = await self.llm_client.chat(
                model_name="gpt-4.1-mini", message=messages, temperature=0.3, max_tokens=4096, timeout=20
            )

            topics: List[Dict[str, Any]] = []
            data = None
            # 1) 直接解析
            try:
                data = json.loads(resp)
            except Exception:
                data = None
            # 2) 从代码块中抽取JSON（```json 或 ```）
            if data is None:
                code_blocks = re.findall(r"```(?:json)?\n([\s\S]*?)\n```", resp)
                
                for block in code_blocks:
                    try:
                        data = json.loads(block)
                        break
                    except Exception:
                        continue
            # 3) 从首个JSON对象/数组片段提取
            if data is None:
                m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", resp)
                if m:
                    try:
                        data = json.loads(m.group(1))
                    except Exception:
                        data = None
            # 统一为列表结构
            arr: List[Dict[str, Any]] = []
            if isinstance(data, list):
                arr = data
            elif isinstance(data, dict) and isinstance(data.get("topics"), list):
                arr = data["topics"]
            for t in arr[:2]:
                topics.append({
                    "type": "chat_topic",
                    "title": self._make_declarative_title(str(t.get("title", "")).strip()),
                    "intro": self._to_declarative(str(t.get("intro", "")).strip()),
                    "keywords": (t.get("keywords", []) or [])[:3]
                })
            topics = [x for x in topics if x.get("title") and x.get("intro")]

            # 若依旧为空，尝试豆包模型重试一次
            if not topics:
                try:
                    debug_print("[聊天话题] GPT为空，改用Doubao重试一次...")
                    resp2 = await self.llm_client.chat(
                        model_name="doubao", message=messages, temperature=0.3, max_tokens=700, timeout=20
                    )
                    data2 = None
                    try:
                        data2 = json.loads(resp2)
                    except Exception:
                        data2 = None
                    if data2 is None:
                        code_blocks2 = re.findall(r"```(?:json)?\n([\s\S]*?)\n```", resp2)
                        
                        for block in code_blocks2:
                            try:
                                data2 = json.loads(block)
                                break
                            except Exception:
                                continue
                    if data2 is None:
                        m2 = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", resp2)
                        if m2:
                            try:
                                data2 = json.loads(m2.group(1))
                            except Exception:
                                data2 = None
                    arr2: List[Dict[str, Any]] = []
                    if isinstance(data2, list):
                        arr2 = data2
                    elif isinstance(data2, dict) and isinstance(data2.get("topics"), list):
                        arr2 = data2["topics"]
                    for t in arr2[:2]:
                        title_raw = str(t.get("title", "")).strip()
                        intro_raw = str(t.get("intro", "")).strip()
                        kws = (t.get("keywords", []) or [])[:3]
                        # 将LLM输出映射到本地分类（Doubao重试路径）
                        text_for_match = " ".join([title_raw, intro_raw] + [str(x) for x in kws if isinstance(x, str)])
                        mapped = self.category_manager.match_text_to_categories(text_for_match, topk=1) or []
                        cat_id = mapped[0][0] if mapped else ""
                        cat_obj = self.category_manager.get_category(cat_id) if cat_id else None
                        topics.append({
                            "type": "chat_topic",
                            "category_id": cat_id,
                            "category_name": (cat_obj.name if cat_obj else ""),
                            "title": self._make_declarative_title(title_raw),
                            "intro": self._to_declarative(intro_raw),
                            "keywords": kws
                        })
                    topics = [x for x in topics if x.get("title") and x.get("intro")]
                except Exception as e:
                    debug_print(f"[聊天话题] Doubao重试异常: {e}")

            # 如仍为空，基于方向关键词构造陈述式兜底
            if not topics:
                kw = [k for k in (direction_keywords or []) if isinstance(k, str)][:2]
                for k in kw:
                    topics.append({
                        "type": "chat_topic",
                        "title": self._make_declarative_title(k),
                        "intro": self._to_declarative(f"围绕{k}展开内容分享，结合日常经验与记忆。"),
                        "keywords": [k]
                    })
            return topics
        except Exception as e:
            debug_print(f"[聊天话题] LLM兜底生成异常: {e}")
            return []

    def _get_recent_recommended_items(self, user_id: str, window: int = 10) -> List[Dict[str, Any]]:
        """读取最近 window 条推荐历史中的推荐项（由 AIService 记录），用于去重与连贯性判断"""
        try:
            user_data = get_user_data(user_id) or {}
            history: List[Dict[str, Any]] = user_data.get("recommendation_history", [])
            recent: List[Dict[str, Any]] = []
            for rec in history[-window:]:
                recent.extend(rec.get("recommendations", []) or [])
            return recent
        except Exception:
            return []

    def _pick_last_chat_topic_context(self, user_id: str) -> Tuple[Optional[str], Optional[str]]:
        """返回最近一次 chat_topic 的 (category_id, intro) 作为连贯上下文"""
        try:
            recent = self._get_recent_recommended_items(user_id, window=20)
            for item in reversed(recent):
                if item.get("type") == "chat_topic":
                    return item.get("category_id"), item.get("intro", "")
            return None, None
        except Exception:
            return None, None

    def _enforce_continuity_and_dedup(self, user_id: str, recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """根据最近历史进行去重，并优先保持与上一次话题类别的连贯性"""
        if not recs:
            return recs
        recent = self._get_recent_recommended_items(user_id, window=15)
        # 近历史去重集合
        recent_titles = set()
        recent_pairs = set()
        recent_categories = []
        for r in recent:
            title = r.get("title") or (r.get("content", {}) or {}).get("title")
            intro = r.get("intro") or (r.get("content", {}) or {}).get("content")
            if title:
                recent_titles.add(title)
            if title or intro:
                recent_pairs.add((title or "", intro or ""))
            cid = r.get("category_id")
            if cid:
                recent_categories.append(cid)
        # 连贯优先的类别
        last_cat, _ = self._pick_last_chat_topic_context(user_id)
        # 去重与排序
        filtered: List[Dict[str, Any]] = []
        seen_pairs = set()
        for x in recs:
            title = x.get("title") or (x.get("content", {}) or {}).get("title") or ""
            intro = x.get("intro") or (x.get("content", {}) or {}).get("content") or ""
            pair = (title, intro)
            if pair in seen_pairs:
                continue
            if pair in recent_pairs:
                # 跳过与最近完全相同的
                continue
            seen_pairs.add(pair)
            filtered.append(x)
        # 将与最后类别相同的条目提升到前面
        if last_cat:
            filtered.sort(key=lambda d: 0 if d.get("category_id") == last_cat else 1)
        return filtered

    def _to_declarative(self, text: str) -> str:
        """将引导语规整为陈述句：去问号、末尾用句号，尽量避免"吗/呢"式疑问。"""
        if not isinstance(text, str):
            return ""
        s = text.strip()
        # 去掉结尾问号
        if s.endswith("？") or s.endswith("?"):
            s = s[:-1]
        # 将常见口语疑问尾词弱化
        for tail in ["吗", "么", "呢", "呀"]:
            if s.endswith(tail):
                s = s[:-1]
                break
        # 避免连续标点，统一句号
        s = s.replace("?", "").replace("？", "")
        if not s.endswith("。"):
            s = s + "。"
        return s

    def _make_declarative_title(self, name: str) -> str:
        name_s = (name or "").strip()
        return f"关于{name_s}的介绍" if name_s else "主题内容介绍"

    def _make_declarative_intro(self, name: str, hint: str = "") -> str:
        base = f"介绍{name.strip()}的相关内容" if name else "介绍相关内容"
        if hint:
            base = base + f"，可以从{hint.strip()}展开"
        return self._to_declarative(base)

    def _varied_declarative(self, name: str, hint: str = "") -> Tuple[str, str]:
        """返回(标题, 引导)的多样化陈述式模板，避免固定措辞"""
        n = (name or "").strip()
        h = (hint or "").strip()
        title_pool = [
            f"关于{n}的介绍" if n else "主题内容介绍",
            f"聚焦{n}的知识要点" if n else "知识要点分享",
            f"走近{n}" if n else "主题导览",
            f"分享{n}的相关见闻" if n else "相关见闻分享",
        ]
        intro_core = []
        if n and h:
            intro_core = [
                f"介绍{n}的相关内容，可以从{h}展开",
                f"梳理{n}的重点信息，包含{h}在内的要点",
                f"围绕{n}进行内容讲解，并结合{h}拓展",
                f"从{h}切入，系统讲述{n}的相关内容",
            ]
        elif n:
            intro_core = [
                f"介绍{n}的相关内容",
                f"系统讲述{n}的要点与脉络",
                f"分享{n}的背景与重点信息",
            ]
        else:
            intro_core = [
                "介绍相关内容",
                "分享相关背景与要点",
            ]
        title = random.choice(title_pool)
        intro = self._to_declarative(random.choice(intro_core))
        return title, intro

    async def _chat_json_try_models(self, models: List[str], messages: List[Dict[str, Any]], temperature: float, max_tokens: int, timeout: int):
        """按顺序尝试多个模型，返回解析后的JSON（dict或list）。"""
        for model in models:
            try:
                resp = await self.llm_client.chat(
                    model_name=model, message=messages, temperature=temperature, max_tokens=max_tokens, timeout=timeout
                )
                data = self._extract_json_from_text(resp)
                if data is not None:
                    return data
            except Exception as e:
                debug_print(f"[LLM] 模型 {model} 调用异常: {e}")
                continue
        return None

    def _extract_json_from_text(self, resp_text: str):
        """从LLM返回文本中提取JSON：优先直接解析，然后代码块，最后首个JSON片段。"""
        try:
            return json.loads(resp_text)
        except Exception:
            pass
        try:
            code_blocks = re.findall(r"```(?:json)?\n([\s\S]*?)\n```", resp_text)
            for block in code_blocks:
                try:
                    return json.loads(block)
                except Exception:
                    continue
        except Exception:
            pass
        try:
            m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", resp_text)
            if m:
                return json.loads(m.group(1))
        except Exception:
            pass
        return None


# 全局推荐系统实例
recommendation_system = ProactiveRecommendationSystem()


async def test_recommendation_system():
    """测试推荐系统功能"""
    print("=== 推荐系统测试 ===")
    
    # 测试用户输入处理
    test_inputs = [
        "我喜欢听音乐，特别是古典音乐",
        "最近想学Python编程",
        "我想了解一些健康养生的知识",
        "有什么好看的电影推荐吗？"
    ]
    
    user_id = "test_user_001"
    
    for i, user_input in enumerate(test_inputs, 1):
        print(f"\n--- 测试 {i}: {user_input} ---")
        
        result = await recommendation_system.process_user_input(user_input, user_id)
        
        print(f"分析结果: {result.get('analysis_result', {})}")
        print(f"推荐内容: {len(result.get('recommendations', []))} 个")
        
        for j, rec in enumerate(result.get('recommendations', [])[:3], 1):
            print(f"  {j}. {rec.get('category_name', '')} - {rec.get('content', {}).get('title', '')}")
    
    # 获取用户偏好摘要
    print(f"\n--- 用户偏好摘要 ---")
    summary = recommendation_system.get_user_preference_summary(user_id)
    print(f"总交互次数: {summary.get('total_interactions', 0)}")
    print("偏好分类:")
    for cat in summary.get('top_categories', []):
        print(f"  - {cat['category_name']}: {cat['preference_score']:.2f} ({cat['interaction_count']} 次)")


if __name__ == "__main__":
    # 运行测试
    asyncio.run(test_recommendation_system())
