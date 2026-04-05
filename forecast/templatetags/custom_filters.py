from django import template
import math

register = template.Library()


@register.filter
def get_item(dictionary, key):
    return dictionary.get(key)


@register.filter
def subtract(value, arg):
    try:
        return float(value) - float(arg)
    except (TypeError, ValueError):
        return 0


@register.filter
def multiply(value, arg):
    try:
        return float(value) * float(arg)
    except (TypeError, ValueError):
        return 0


@register.filter
def divide(value, arg):
    try:
        return float(value) / float(arg) if float(arg) != 0 else 0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0


@register.filter
def is_negative(value):
    try:
        return float(value) < 0
    except (TypeError, ValueError):
        return False


@register.filter
def sum_values(dictionary):
    try:
        if dictionary is None:
            return 0
        if not hasattr(dictionary, "values"):
            return float(dictionary) if dictionary else 0
        return sum(float(v) for v in dictionary.values())
    except (TypeError, ValueError):
        return 0


@register.filter
def format_month(m):
    s = str(m).replace(".0", "")
    if "-" in s:
        return s
    if len(s) == 1:
        return f"2026-0{s}"
    return f"2026-{s}"


@register.filter
def abs_filter(value):
    try:
        return abs(float(value))
    except (TypeError, ValueError):
        return 0


@register.filter
def div(value, arg):
    try:
        return float(value) / float(arg) if float(arg) != 0 else 0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0


@register.filter
def sort(value):
    """对字典或列表进行排序，返回排序后的items"""
    if hasattr(value, "items"):
        return sorted(value.items(), key=lambda x: x[0])
    try:
        return sorted(value)
    except (TypeError, ValueError):
        return value
