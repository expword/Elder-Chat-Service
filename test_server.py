import grpc
from core.ai_service_pb2.ai_service_pb2 import UserMessageRequest
from core.ai_service_pb2.ai_service_pb2 import UserMessageResponse
from core.ai_service_pb2 import ai_service_pb2_grpc

from datetime import datetime
now = datetime.now()
print(now.strftime("%Y-%m-%d %H:%M:%S"))

def run():
    # 连接到本地gRPC服务器
    channel = grpc.insecure_channel("192.168.2.119:60052")
    stub = ai_service_pb2_grpc.AIServiceStub(channel)

    print("请输入内容，按 Ctrl+C 退出。")
    try:
        while True:
            user_input = input("你：").strip()
            if not user_input:
                continue  # 跳过空输入

            # 构造请求
            request = UserMessageRequest(
                user_input=user_input,
                user_id= "179437619306560000",#"167826228953824000",#"1794376045915600000",#"167826228951088000",#"167826228951004000",#"277081977363560000",#"2001",#"179437604591560000",#"537971611258480000",#"179437619304640000",#"277081977363560000",#"179437619304640000",#"66666",#"537971611258480000",#"66666",#"537971606083520000",  #"179437604591520000",
                user_language="zh",
                user_type="1",
                user_country="CN",
                box_imu_value="0,0,0",
                box_touch_value="touched",
                box_battery_value="90%",
                box_cancel=False,
                reserved_param_1="",
                reserved_param_2="",
                reserved_param_3="",
                request_id="req_001",
                timestamp=0,
            )

            # 调用ProcessUserMessage RPC
            response: UserMessageResponse = stub.ProcessUserMessage(request)

            # 打印响应
            print("AI：", response.message)
            # 你也可以打印其它信息，比如：
            # print("处理结果:", response.result)
            # print("请求ID:", response.request_id)
            # print("是否工具调用:", response.is_tool_call)
            # print("工具名称:", response.tool_name)
            # print("工具参数:", response.tool_params)
    except KeyboardInterrupt:
        print("\n已退出。")


if __name__ == "__main__":
    run()
