def decorate(function):
    return function


class Example:
    @decorate
    def first(self):
        def nested():
            return "nested"

        return nested()

    @decorate
    def second(self):
        return 2

    @staticmethod
    def third():
        return 3

    @classmethod
    def fourth(cls):
        return cls

    def fifth(self):
        return 5
