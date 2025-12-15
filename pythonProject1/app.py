import pika
import json

# RabbitMQ服务器的连接参数
credentials = pika.PlainCredentials('lp', 'printfL')
parameters = pika.ConnectionParameters('113.45.158.16',
                                        5672,
                                        '/',
                                        credentials)

# 建立连接
connection = pika.BlockingConnection(parameters)
channel = connection.channel()

# 声明队列
channel.queue_declare(queue='demo', durable=True)

# 定义消息处理函数
def callback(ch, method, properties, body):
    try:
        # 将消息体从字节类型转换为字符串
        message = body.decode('utf-8')
        # 解析JSON消息
        data = json.loads(message)
        # 打印解析后的数据
        print(f"Received data: {data}")
    except json.JSONDecodeError as e:
        print(f"Failed to decode JSON: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")

# 消费消息
channel.basic_consume(queue='demo.queue', on_message_callback=callback, auto_ack=True)

print(' [*] Waiting for messages. To exit press CTRL+C')
channel.start_consuming()