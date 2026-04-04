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
        return sum(float(v) for v in dictionary.values())
    except (TypeError, ValueError):
        return 0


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
