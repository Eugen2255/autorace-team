"""ardupilot_msgs/ModeSwitch carried in example_interfaces/AddTwoInts."""

from example_interfaces.srv import AddTwoInts


Query, Answer = AddTwoInts.Request, AddTwoInts.Response
Query.mode = property(lambda query: query.a, lambda query, mode: setattr(query, "a", mode))
Answer.curr_mode = property(lambda answer: answer.sum,
                            lambda answer, mode: setattr(answer, "sum", mode))
Answer.status = property(lambda answer: answer.sum != 0, lambda answer, status: None)


class Request(Query):
    def __init__(self, mode=0, **fields):
        super().__init__(**fields)
        self.a = mode


Request.__name__, Request.__module__ = Query.__name__, Query.__module__


class ModeSwitch(AddTwoInts):
    Request = Request
