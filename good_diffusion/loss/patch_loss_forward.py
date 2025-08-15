import torch
import torch.nn as nn
from omegaconf import ListConfig
from collections.abc import Iterable


def _process_splits(splits_list):
    if isinstance(splits_list, str):
        splits_list = splits_list.split(',')
        splits_list = [int(_) for _ in splits_list]
    # see if splits_list is a iterable
    elif isinstance(splits_list, ListConfig):
        splits_list = list(splits_list)
    elif isinstance(splits_list, Iterable):
        pass
    else:
        splits_list = [splits_list]
    return splits_list


def patch_perceptual_loss(perceptual_loss, first, second, rule=None,):
    if rule is None or rule == 'None' or rule == 'none':
        return perceptual_loss(first, second)

    # the perceptual_loss only work for 3 channels, but the input may have more channels
    # so we need to re-do the perceptual_loss for each channel based on the rule
    # perceptual_loss will be [N, 1, 1, 1]

    # rule will be like '3,1,1' etc
    total_num_of_channels = first.shape[1]
    # rule = [int(x) for x in rule.split(',')]
    rule = _process_splits(rule)
    assert max(rule) <= 3, 'The perceptual loss only works for 3 channels'
    assert (2 not in rule), 'The perceptual loss only works for 1/3 channels'
    assert sum(
        rule) == total_num_of_channels, 'The rule must sum to the number of channels in the input'
    # take the respective channels
    with torch.no_grad():
        splits_first = list(torch.split(first, rule, dim=1))
        splits_second = list(torch.split(second, rule, dim=1))
        sum_of_loss = torch.zeros(first.shape[0], 1, 1, 1).type_as(first)
        for idx, channels in enumerate(rule):
            if channels == 3:
                sum_of_loss += perceptual_loss(
                    splits_first[idx], splits_second[idx])
            elif channels == 1:
                # sum_of_loss += perceptual_loss(
                #     splits_first[idx].repeat(1, 3, 1, 1), splits_second[idx].repeat(1, 3, 1, 1))
                sum_of_loss += perceptual_loss(
                    splits_first[idx], splits_second[idx])
    return sum_of_loss


def patch_discriminator_forward(disc, inputs, rule=None,):
    if rule is None or rule == 'None' or rule == 'none':
        return disc(inputs)

    total_num_of_channels = inputs.shape[1]
    # if isinstance(rule, str):
    #     rule = [int(x) for x in rule.split(',')]
    # elif isinstance(rule, list) or isinstance(rule, tuple):
    #     rule = rule
    # else:
    #     rule = [rule]
    rule = _process_splits(rule)
    assert max(rule) <= 3, 'The perceptual loss only works for 3 channels'
    assert (2 not in rule), 'The perceptual loss only works for 1/3 channels'
    assert sum(
        rule) == total_num_of_channels, 'The rule must sum to the number of channels in the input'

    inputs_splits = list(torch.split(inputs, rule, dim=1))

    if rule[0] == 3:
        sum_of_loss = disc(inputs_splits[0])
    elif rule[0] == 1:
        sum_of_loss = disc(inputs_splits[0].repeat(1, 3, 1, 1))

    for idx in range(1, len(rule)):
        if rule[idx] == 3:
            sum_of_loss += disc(inputs_splits[idx])
        elif rule[idx] == 1:
            sum_of_loss += disc(inputs_splits[idx].repeat(1, 3, 1, 1))
    return sum_of_loss
