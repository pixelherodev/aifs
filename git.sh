#!/bin/bash
tool=$1
shift
echo "git/$tool $*" | nc -w10 urithiru 17060

