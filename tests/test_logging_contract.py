import json
from saa_xai.logging_utils import build_logger, log


def test_logger_persists_human_and_structured_event_logs(tmp_path):
    logger=build_logger(tmp_path)
    log(logger,'TEST_STAGE','hello')
    for handler in logger.handlers:
        handler.flush()
    human=(tmp_path/'execution.log').read_text(encoding='utf-8')
    event=(tmp_path/'events.jsonl').read_text(encoding='utf-8').strip().splitlines()[-1]
    payload=json.loads(event)
    assert '[TEST_STAGE] hello' in human
    assert payload['stage']=='TEST_STAGE'
    assert payload['message']=='hello'
    assert payload['level']=='INFO'
    assert payload['timestamp_utc']


def test_logger_persists_exception_traceback(tmp_path):
    logger=build_logger(tmp_path)
    try:
        raise RuntimeError('boom')
    except RuntimeError:
        logger.exception('run failed', extra={'stage':'ERROR'})
    for handler in logger.handlers:
        handler.flush()
    human=(tmp_path/'execution.log').read_text(encoding='utf-8')
    payload=json.loads((tmp_path/'events.jsonl').read_text(encoding='utf-8').strip().splitlines()[-1])
    assert '[ERROR] run failed' in human
    assert 'RuntimeError: boom' in human
    assert payload['stage']=='ERROR'
    assert 'RuntimeError: boom' in payload['exception']
