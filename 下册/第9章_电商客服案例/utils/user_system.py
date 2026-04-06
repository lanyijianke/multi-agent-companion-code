"""
用户系统模拟

【教学目的】
- 演示用户画像在客服系统中的应用
- 展示个性化服务的实现
- 理解用户上下文的重要性

【使用方式】
from utils.user_system import get_user_profile, select_user

user = select_user()
profile = get_user_profile(user["user_id"])
"""

from typing import Dict, Optional
from datetime import datetime
from utils.personality import PersonalityManager # 【新增】获取人格配置

# 模拟用户数据库
MOCK_USERS = {
    "张三": {
        "user_id": "U001",
        "name": "张三",
        "membership": "VIP",
        "phone": "138****1234",
        "email": "zhangsan@example.com",
        "recent_orders": ["ORDER_001", "ORDER_002"],
        "total_orders": 15,
        "total_spent": 25680.00,
        "preferences": {
            "favorite_categories": ["数码", "家电"],
            "communication_style": "详细",  # 详细 | 简洁
            "concerns": ["退货政策", "发货速度"]
        },
        "created_at": "2024-01-15"
    },
    "李四": {
        "user_id": "U002",
        "name": "李四",
        "membership": "普通",
        "phone": "139****5678",
        "email": "lisi@example.com",
        "recent_orders": ["ORDER_003"],
        "total_orders": 3,
        "total_spent": 1299.00,
        "preferences": {
            "favorite_categories": ["服饰"],
            "communication_style": "简洁",
            "concerns": ["优惠活动"]
        },
        "created_at": "2025-12-20"
    },
    "王五": {
        "user_id": "U003",
        "name": "王五",
        "membership": "金卡",
        "phone": "136****9012",
        "email": "wangwu@example.com",
        "recent_orders": ["ORDER_004", "ORDER_005", "ORDER_006"],  # 更新为实际数据库中的订单
        "total_orders": 28,
        "total_spent": 45230.00,
        "preferences": {
            "favorite_categories": ["数码", "运动"],
            "communication_style": "详细",
            "concerns": ["产品质量", "售后服务"]
        },
        "created_at": "2023-06-10"
    }
}


def list_users() -> Dict:
    """列出所有可用用户"""
    return MOCK_USERS


def get_user_profile(user_id: str) -> Optional[Dict]:
    """根据用户ID获取用户详情"""
    for user_name, user_data in MOCK_USERS.items():
        if user_data["user_id"] == user_id:
            return user_data
    return None


def get_user_by_name(name: str) -> Optional[Dict]:
    """根据姓名获取用户"""
    return MOCK_USERS.get(name)


def select_user() -> Optional[Dict]:
    """
    交互式用户选择
    
    返回选中的用户信息，如果选择游客则返回 None
    """
    print("\n" + "="*50)
    print("👤 用户身份选择")
    print("="*50)
    print("\n请选择您的身份：")
    
    user_list = list(MOCK_USERS.keys())
    for idx, name in enumerate(user_list, 1):
        user = MOCK_USERS[name]
        membership_emoji = {
            "VIP": "💎",
            "金卡": "🥇",
            "普通": "👤"
        }.get(user["membership"], "👤")
        
        print(f"{idx}. {name} {membership_emoji} ({user['membership']}会员, {user['total_orders']}次购买)")
    
    print(f"{len(user_list) + 1}. 游客（无历史记录）")
    
    while True:
        try:
            choice = input(f"\n请输入选项 (1-{len(user_list) + 1}): ").strip()
            choice_num = int(choice)
            
            if 1 <= choice_num <= len(user_list):
                selected_name = user_list[choice_num - 1]
                selected_user = MOCK_USERS[selected_name]
                print(f"\n✅ 已选择: {selected_name} ({selected_user['membership']}会员)")
                return selected_user
            elif choice_num == len(user_list) + 1:
                print("\n✅ 已选择: 游客模式")
                return None
            else:
                print(f"❌ 无效选项，请输入 1-{len(user_list) + 1}")
        except ValueError:
            print("❌ 请输入数字")
        except KeyboardInterrupt:
            print("\n\n已取消选择")
            return None


def get_welcome_message(user: Optional[Dict]) -> str:
    """生成个性化欢迎语 (集成人格与能力边界)"""
    
    # 1. 获取默认接待专员的人格 (售前-小惠)
    try:
        config = PersonalityManager.get_config().get("presales", {})
        name = config.get("name", "智能助手")
        # 简单提取一句口头禅作为开场调味
        catchphrase = config.get("catchphrases", ["你好"])[0]
    except:
        name = "智能助手"
        catchphrase = "你好"

    # 2. 构建开场白
    if not user:
        return f"{catchphrase}！我是您的接待专员【{name}】。我能为您介绍商品、查询优惠，如果是订单售后问题，请提供订单号哦。"
    
    user_name = user["name"]
    membership = user["membership"]
    
    # 根据会员等级调整称呼 (结合人格语气)
    if membership == "VIP" or membership == "金卡":
        greeting = f"{catchphrase}！尊贵的 {membership} 会员 {user_name}，欢迎回家～"
    else:
        greeting = f"{catchphrase}！{user_name}，很高兴为您服务。"
    
    try:
        config_after = PersonalityManager.get_config().get("aftersales", {})
        after_name = config_after.get("name", "售后专员")
        
        config_complaint = PersonalityManager.get_config().get("complaint", {})
        complaint_name = config_complaint.get("name", "投诉专员")
    except:
        after_name = "售后专员"
        complaint_name = "投诉专员"

    # 3. 明确能力边界 (Capability Boundaries)
    # 使用 format() 动态填入所有人名，彻底消除 Hardcode
    capabilities = "\n我是 {name}，我可以为您：\n✅ 推荐超棒的商品\n✅ 解答优惠活动\n\n📌 如果您包含以下需求，我会帮您转接专员：\n- 查订单/退款 -> 请找【{after_name}】\n- 投诉反馈 -> 请找【{complaint_name}】".format(
        name=name,
        after_name=after_name,
        complaint_name=complaint_name
    )
    
    msg = f"{greeting}\n{capabilities}\n\n"

    # 如果有最近订单
    if user.get("recent_orders"):
        order_count = len(user["recent_orders"])
        msg += f"检测到您有 {order_count} 个近期订单，需要帮您查询状态吗？"
    else:
        msg += "今天想看点什么呢？"
        
    return msg


def format_user_context(user: Optional[Dict]) -> str:
    """
    格式化用户上下文信息（用于传递给 大模型）
    
    【教学说明】
    这个函数展示了如何将用户画像转化为 大模型 可理解的上下文。
    在真实系统中，这些信息会影响 AI 的回复风格和内容。
    """
    if not user:
        return "用户类型：游客（无历史记录）"
    
    context_parts = [
        f"用户姓名：{user['name']}",
        f"会员等级：{user['membership']}",
        f"历史订单数：{user['total_orders']}",
        f"累计消费：¥{user['total_spent']:.2f}",
        f"沟通偏好：{user['preferences']['communication_style']}"
    ]
    
    if user.get("recent_orders"):
        context_parts.append(f"最近订单：{', '.join(user['recent_orders'][:3])}")
    
    if user['preferences'].get("concerns"):
        concerns = ', '.join(user['preferences']['concerns'])
        context_parts.append(f"关注的问题：{concerns}")
    
    return "\n".join(context_parts)


def get_user_stats_summary(user: Optional[Dict]) -> str:
    """获取用户统计摘要（用于显示）"""
    if not user:
        return "游客模式 - 无用户数据"
    
    return f"""
👤 用户信息:
   姓名: {user['name']}
   会员: {user['membership']}
   订单: {user['total_orders']}次
   消费: ¥{user['total_spent']:.2f}
"""
