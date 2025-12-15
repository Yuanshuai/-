from pynput.keyboard import Key, Listener
from datetime import datetime, timedelta
import threading

# 特殊按键的映射
special_keys = {
    Key.space: ' ',
    Key.enter: '\\n',
    Key.tab: '\\t',
    Key.backspace: '\\b',
    Key.delete: '\\d',
    # 可以添加更多特殊按键的映射
}

class KeyboardMonitor:
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.input_text = []
        self.file_path = 'keylog.txt'
        self.keywords = ['def', 'class', 'if', 'else', 'while', 'for', 'import', 'return']

    def clear_log_file(self):
        open(self.file_path, 'w').close()

    def on_press(self, key):
        try:
            if key.char:
                self.input_text.append(key.char)
            elif key in special_keys:
                # 特殊按键处理
                self.input_text.append(special_keys[key])
        except AttributeError:
            # 忽略没有字符或特殊按键的对象
            return

        current_time = datetime.now()
        if self.start_time is None:
            self.start_time = current_time
        self.end_time = current_time
        print(''.join(self.input_text), end='')

    def check_and_log_input(self):
        if self.start_time is not None and self.end_time is not None:
            text = "".join(self.input_text)
            duration = (self.end_time - self.start_time).total_seconds()
            start_time_str = self.start_time.strftime('%H:%M:%S')
            with open(self.file_path, 'a') as file:
                file.write(f'{start_time_str}, {duration}, {text}\n')
            self.input_text = []
            self.start_time = None
            self.end_time = None

    def check_timeout(self):
        while True:
            if self.start_time and (datetime.now() - self.end_time) > timedelta(seconds=3):
                self.check_and_log_input()
            threading.Event().wait(1)

    def start(self):
        self.clear_log_file()
        self.timeout_thread = threading.Thread(target=self.check_timeout)
        self.timeout_thread.daemon = True
        self.timeout_thread.start()
        with Listener(on_press=self.on_press) as listener:
            listener.join()

    def stop(self):
        # Add any necessary cleanup here
        pass

if __name__ == '__main__':
    a = KeyboardMonitor()
    a.start()