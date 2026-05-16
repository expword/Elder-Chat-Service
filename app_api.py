import os
import traceback
from flask import Flask, request, jsonify
from asgiref.wsgi import WsgiToAsgi
from core.redis_utils import get_user_data, save_user_data
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # 这行代码启用 CORS，允许所有来源（不推荐在生产环境使用）

# 定义基础目录

BASE_DIR = os.path.join(os.getcwd(), "data", "autobio_outputs")


# rest of your Flask app code...


@app.route('/get_risk_level', methods=['GET'])
def get_risk_level():
    """
    获取用户当前风险等级
    返回用户的 current_risk_level 和相关信息
    """
    # 从请求参数中获取用户ID
    user_id = request.args.get('user_id')

    if not user_id:
        return jsonify({"error": "missing user_id in request"}), 400

    try:
        # 获取用户数据
        user_data = get_user_data(user_id)
        
        if not user_data:
            return jsonify({
                "error": "user not found",
                "user_id": user_id
            }), 404

        # 获取风险等级，默认为 green
        current_risk_level = user_data.get('current_risk_level', 'green')
        
        # 返回结果
        response_data = {
            "user_id": user_id,
            "current_risk_level": current_risk_level,
            "timestamp": int(__import__('time').time())
        }
        
        # 可选：如果需要更多信息，可以添加
        """if 'ema' in user_data:
            ema_data = user_data['ema']
            if 'passive' in ema_data:
                passive_data = ema_data['passive']
                response_data['additional_info'] = {
                    'turns': passive_data.get('turns', 0),
                    'window_days': passive_data.get('window_days', 30)
                }"""
        
        return jsonify(response_data), 200
        
    except Exception as e:
        print(f"[API] 获取风险等级失败: {e}")
        print(f"[API] 异常类型: {type(e).__name__}")
        print(f"[API] 异常详情: {str(e)}")
        print(f"[API] 异常堆栈:\n{traceback.format_exc()}")
        return jsonify({
            "error": f"failed to get risk level: {str(e)}",
            "user_id": user_id
        }), 500


@app.route('/set_risk_level', methods=['POST'])
def set_risk_level():
    """
    设置用户当前风险等级
    接受 JSON 请求体，包含 user_id 和 new_risk_level
    """
    try:
        # 获取 JSON 数据
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "missing JSON data in request body"}), 400
            
        user_id = data.get('user_id')
        new_risk_level = data.get('risk_level')
        
        if not user_id:
            return jsonify({"error": "missing user_id in request"}), 400
            
        if not new_risk_level:
            return jsonify({"error": "missing risk_level in request"}), 400
        
        # 验证风险等级值
        valid_levels = ['green', 'yellow', 'orange', 'red']
        if new_risk_level not in valid_levels:
            return jsonify({
                "error": f"invalid risk_level. Must be one of: {', '.join(valid_levels)}",
                "provided": new_risk_level
            }), 400
        
        # 获取用户数据
        user_data = get_user_data(user_id)
        
        if not user_data:
            return jsonify({
                "error": "user not found",
                "user_id": user_id
            }), 404
        
        # 记录旧值
        old_risk_level = user_data.get('current_risk_level', 'green')
        
        # 更新风险等级
        user_data['current_risk_level'] = new_risk_level
        
        # 保存用户数据
        save_user_data(user_id, user_data)
        
        # 返回结果
        return jsonify({
            "user_id": user_id,
            "old_risk_level": old_risk_level,
            "new_risk_level": new_risk_level,
            "timestamp": int(__import__('time').time()),
            "message": "risk level updated successfully"
        }), 200
        
    except Exception as e:
        print(f"[API] 设置风险等级失败: {e}")
        print(f"[API] 异常类型: {type(e).__name__}")
        print(f"[API] 异常详情: {str(e)}")
        print(f"[API] 异常堆栈:\n{traceback.format_exc()}")
        return jsonify({
            "error": f"failed to set risk level: {str(e)}"
        }), 500


@app.route('/get_autobio', methods=['GET'])
def get_autobio():
    # 从请求参数中获取用户ID
    user_id = request.args.get('user_id')

    if not user_id:
        return jsonify({"error": "missing user_id in request"}), 400

    # 定位用户目录
    user_dir = os.path.join(BASE_DIR, user_id)
    if not os.path.exists(user_dir):
        return jsonify({"error": "user directory not found"}), 404

    # 获取用户目录中的全部日期文件夹
    try:
        # 列出所有目录，并按名称排序（降序）
        date_dirs = sorted(
            [d for d in os.listdir(user_dir) if os.path.isdir(os.path.join(user_dir, d))],
            reverse=True
        )
    except Exception as e:
        print(f"[API] 获取报告列表失败: {e}")
        print(f"[API] 异常类型: {type(e).__name__}")
        print(f"[API] 异常详情: {str(e)}")
        print(f"[API] 异常堆栈:\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

    if not date_dirs:
        return jsonify({"error": "no date directories found for the user"}), 404

    # 定位最新的日期目录
    latest_date_dir = os.path.join(user_dir, date_dirs[0])
    chapters_file = os.path.join(latest_date_dir, "chapters.md")

    if not os.path.exists(chapters_file):
        return jsonify({"error": f"chapters.md not found in {latest_date_dir}"}), 404

    # 读取并返回 chapters.md 的内容
    try:
        with open(chapters_file, 'r', encoding='utf-8') as file:
            content = file.read()
        return jsonify({"user_id": user_id, "content": content}), 200
    except Exception as e:
        print(f"[API] 获取报告内容失败: {e}")
        print(f"[API] 异常类型: {type(e).__name__}")
        print(f"[API] 异常详情: {str(e)}")
        print(f"[API] 异常堆栈:\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route('/update_user_data', methods=['POST'])
def update_user_data():
    """
    更新用户数据接口
    接受 JSON 请求体，包含 user_id, key 和 value
    """
    try:
        # 获取 JSON 数据
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "missing JSON data in request body"}), 400
            
        user_id = data.get('user_id')
        key = data.get('key')
        value = data.get('value')
        
        if not user_id:
            return jsonify({"error": "missing user_id in request"}), 400
            
        if not key:
            return jsonify({"error": "missing key in request"}), 400
        
        # 获取用户数据
        user_data = get_user_data(user_id)
        
        if not user_data:
            return jsonify({
                "error": "user not found",
                "user_id": user_id
            }), 404
        
        # 记录旧值
        old_value = user_data.get(key)
        
        # 更新用户数据
        user_data[key] = value
        
        # 保存用户数据
        save_user_data(user_id, user_data)
        
        # 返回结果
        return jsonify({
            "user_id": user_id,
            "key": key,
            "old_value": old_value,
            "new_value": value,
            "timestamp": int(__import__('time').time()),
            "message": "user data updated successfully"
        }), 200
        
    except Exception as e:
        print(f"[API] 更新用户数据失败: {e}")
        print(f"[API] 异常类型: {type(e).__name__}")
        print(f"[API] 异常详情: {str(e)}")
        print(f"[API] 异常堆栈:\n{traceback.format_exc()}")
        return jsonify({
            "error": f"failed to update user data: {str(e)}"
        }), 500


# Wrap Flask app using WsgiToAsgi for ASGI compatibility
asgi_app = WsgiToAsgi(app)

# When running directly, Flask development server can still be used
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
