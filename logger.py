class FileLogger:
    def __init__(self, path):
        self._f = open(path, 'w', encoding='utf-8')

    def debug(self, msg):
        self._f.write(msg + '\n')
        self._f.flush()

    def info(self, msg):
        self._f.write('[INFO] ' + msg + '\n')
        self._f.flush()

    def warning(self, msg):
        self._f.write('[WARNING] ' + msg + '\n')
        self._f.flush()

    def error(self, msg):
        self._f.write('[ERROR] ' + msg + '\n')
        self._f.flush()

    def close(self):
        self._f.close()