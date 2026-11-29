"""A user's seed shown as its shape: names where a seed gives them, each other value as its type."""

from pyct.run.seed_shapes import seed_shape

ANN = {"__class__": "m::Customer", "name": "ann", "age": 30}


# llm-seeds-user-shape
def test_a_seed_shows_its_parameter_names_and_each_value_s_type() -> None:
    seed = {"s": "abc", "n": 98765, "x": 2.5, "b": True, "none": None}

    assert seed_shape(seed, None) == (
        '{"s": <str>, "n": <int>, "x": <float>, "b": <bool>, "none": <null>}'
    )


# llm-seeds-user-shape
def test_an_object_form_keeps_its_class_and_constructor_parameter_names() -> None:
    order = {"__class__": "m::Order", "customer": ANN, "__args__": [7]}
    seed = {"cs": [ANN, ANN], "by": {"first": ANN}, "o": order}

    customer = '{"__class__": "m::Customer", "name": <str>, "age": <int>}'
    assert seed_shape(seed, None) == (
        f'{{"cs": [{customer}], "by": {{<str>: {customer}}},'
        f' "o": {{"__class__": "m::Order", "customer": {customer}, "__args__": [<int>]}}}}'
    )


# llm-seeds-user-shape
def test_an_object_form_s_args_keep_their_positions() -> None:
    seed = {"p": {"__class__": "m::Point", "__args__": [1, "a", 2, 1]}}

    assert seed_shape(seed, None) == (
        '{"p": {"__class__": "m::Point", "__args__": [<int>, <str>, <int>, <int>]}}'
    )


# llm-seeds-user-shape
def test_an_object_form_inside_a_list_shows_the_forms_it_holds() -> None:
    first = {"__class__": "m::Order", "customer": ANN, "total": 5}
    second = {"__class__": "m::Order", "customer": None, "total": 1.5}

    customer = '{"__class__": "m::Customer", "name": <str>, "age": <int>}'
    assert seed_shape({"os": [first, second, first]}, None) == (
        f'{{"os": [{{"__class__": "m::Order", "customer": {customer}, "total": <int>}}'
        ' | {"__class__": "m::Order", "customer": <null>, "total": <float>}]}'
    )


# llm-seeds-user-shape
def test_a_plain_dict_and_a_list_show_only_types() -> None:
    seed = {
        "d": {"secret": 1, "!__class__": "x", "other": 2},
        "xs": [1, "a", 2, None, [3]],
        "empty": [{}, []],
    }

    assert seed_shape(seed, None) == (
        '{"d": {<str>: <int> | <str>}, "xs": [<int> | <str> | <null> | [<int>]],'
        ' "empty": [{} | []]}'
    )


# llm-seeds-user-shape
def test_a_method_s_self_shows_its_constructor_parameter_names() -> None:
    seed = {"self": {"owner": "admin", "limits": {"top": 3}}, "discount": 0}

    assert seed_shape(seed, "self") == (
        '{"self": {"owner": <str>, "limits": {<str>: <int>}}, "discount": <int>}'
    )
    assert seed_shape(seed, None) == '{"self": {<str>: <str> | {<str>: <int>}}, "discount": <int>}'
