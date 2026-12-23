import json
from copy import deepcopy

import pytest
from PIL import Image

import whole_tree_category_dedup as review
from manual_taxonomy import ManualTaxonomy, ROOT_ID


def fixture_data(tmp_path):
    work = tmp_path / 'work'
    work.mkdir()
    taxonomy = ManualTaxonomy(work / 'manual_taxonomy_dynamic.json')
    parent = next(n for n in taxonomy.children(ROOT_ID) if n['label'] == 'Apparel')
    leaves = [taxonomy.add_dynamic(parent['id'], en, 'type definition', zh, '类型定义')
              for en, zh in [('type a', '类型甲'), ('type b', '类型乙'), ('type c', '类型丙')]]
    rows = [{
        'instance_id': f'i{i}', 'annotation_complete': True,
        'object_name_hint': n['label'], 'display_name_zh': n['label_zh'],
        'object_description': 'visible object', 'object_description_zh': '可见物体',
        'category_path': taxonomy.path_to(n['id']),
        'attributes': {'category': n['label'], 'color': 'white', 'size': 'medium',
                       'material': 'fabric', 'shape': 'deformable', 'texture': 'fibrous'},
        'attributes_zh': {'category': n['label_zh']}, 'attribute_paths': {},
    } for i, n in enumerate(leaves)]
    path = work / 'attributes.jsonl'
    write_rows(path, rows)
    (work / 'dedup_tree_layout.json').write_text('{"old_tree":true}')
    return work, taxonomy, parent, leaves, rows, path


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def merge_plan(nodes):
    return {'merges': [{
        'source_ids': [n['id'] for n in nodes[:2]], 'keep_id': nodes[0]['id'],
        'name_en': 'unified type', 'name_zh': '统一类型',
        'definition_en': 'a basic type', 'definition_zh': '基础物体类型', 'reason': '同一基础类型',
    }], 'refinements': [], 'review': []}


class PlanBackend:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def generate_json(self, images, prompt, max_new_tokens):
        self.calls.append((images, prompt))
        assert images is None
        return deepcopy(self.plan), '{}'


def test_tree_prompt_omits_node_definitions_and_preserves_hierarchy(tmp_path):
    _, _, _, _, rows, _ = fixture_data(tmp_path)
    nodes, fixed = review.tree_from_rows(rows)
    leaf = rows[0]['category_path'][-1]['id']
    nodes[leaf]['definition'] = 'SECRET_VERBOSE_DEFINITION'
    nodes[leaf]['definition_zh'] = '不应发送的节点说明'
    nodes[leaf]['is_fallback'] = True
    prompt = review.whole_tree_prompt(nodes, fixed)
    payload = prompt.split('All nodes (id, parent_id, label_zh in Chinese):\n', 1)[1].split('\n', 1)[0]
    sent = json.loads(payload)
    assert {n['id'] for n in sent} == set(nodes)
    assert all(n['parent_id'] == nodes[n['id']].get('parent_id') for n in sent)
    assert all(set(n) <= {'id', 'parent_id', 'label_zh', 'is_fallback', 'role'} for n in sent)
    assert all(n['role'] == ('fixed_context' if n['id'] in fixed else 'concrete_type') for n in sent)
    assert next(n for n in sent if n['id'] == leaf)['is_fallback']
    assert 'SECRET_VERBOSE_DEFINITION' not in prompt
    assert '不应发送的节点说明' not in prompt


def test_categories_run_concurrently_with_isolated_node_sets(tmp_path):
    import threading
    _, taxonomy, parent, leaves, rows, _ = fixture_data(tmp_path)
    other = next(n for n in taxonomy.children(ROOT_ID) if n['id'] != parent['id'])
    nodes, fixed = review.tree_from_rows(rows)
    foreign = {**leaves[2], 'id': 'foreign-leaf', 'parent_id': other['id']}
    nodes[foreign['id']] = foreign
    barrier = threading.Barrier(2, timeout=5)

    class Backend:
        concurrency = 2
        def generate_json(self, images, prompt, max_new_tokens):
            assert images is None
            sent = json.loads(prompt.split('All nodes (id, parent_id, label_zh in Chinese):\n')[1].split('\n')[0])
            ids = {n['id'] for n in sent}
            assert (foreign['id'] in ids) != (leaves[0]['id'] in ids)
            barrier.wait()
            return {'merges': [], 'refinements': [], 'review': []}, '{}'

    plan, records = review.review_categories(Backend(), nodes, fixed, tmp_path)
    assert len(records) == 2
    assert not plan['merges']
    after, _, _ = review.apply_plan(rows, nodes, fixed, plan, Backend())
    assert not any(r.get('category_review') for r in after)


def test_branch_plan_rejects_foreign_node_ids(tmp_path):
    _, _, _, leaves, rows, _ = fixture_data(tmp_path)
    nodes, fixed = review.tree_from_rows(rows)
    plan = merge_plan(leaves)
    plan['merges'][0]['source_ids'][1] = 'foreign-leaf'
    with pytest.raises(ValueError):
        review.review_categories(PlanBackend(plan), nodes, fixed, tmp_path)


def test_resume_reuses_valid_plan_only_for_identical_initial_tree(tmp_path):
    _, _, _, leaves, rows, _ = fixture_data(tmp_path)
    nodes, fixed = review.tree_from_rows(rows)
    history = tmp_path / 'history'
    old, new = history / 'old', history / 'new'
    old.mkdir(parents=True)
    new.mkdir()
    parent = leaves[0]['parent_id']
    review.write_json(old / 'initial_tree.json', {'nodes': list(nodes.values()), 'review_policy_version': review.REVIEW_POLICY_VERSION})
    review.write_json(old / 'category_plans.json', {parent: {'plan': merge_plan(leaves)}})
    backend = PlanBackend({'merges': [], 'refinements': [], 'review': []})
    plan, _ = review.review_categories(backend, nodes, fixed, new)
    assert plan['merges'] == merge_plan(leaves)['merges']
    assert not backend.calls
    nodes[leaves[0]['id']]['label_zh'] = '新名称'
    plan, _ = review.review_categories(backend, nodes, fixed, new)
    assert len(backend.calls) == 1
    assert not plan['merges']


def test_failed_branch_does_not_drop_successful_other_branch(tmp_path):
    _, taxonomy, parent, leaves, rows, _ = fixture_data(tmp_path)
    other = next(n for n in taxonomy.children(ROOT_ID) if n['id'] != parent['id'])
    nodes, fixed = review.tree_from_rows(rows)
    nodes['foreign'] = {**leaves[0], 'id': 'foreign', 'parent_id': other['id']}
    class Backend:
        concurrency = 2
        def generate_json(self, images, prompt, **kwargs):
            if '"foreign"' in prompt:
                return merge_plan(leaves), '{}'
            return {'merges': [], 'refinements': [], 'review': []}, '{}'
    with pytest.raises(ValueError, match='部分大类'):
        review.review_categories(Backend(), nodes, fixed, tmp_path)
    saved = json.loads((tmp_path / 'category_plans.json').read_text())
    assert set(saved) == {parent['id']}
    assert (tmp_path / 'category_errors.json').exists()


@pytest.mark.parametrize('different_attributes', [False, True])
def test_whole_tree_merge_preserves_objects_and_attribute_cluster_boundaries(tmp_path, different_attributes):
    work, taxonomy, parent, leaves, rows, path = fixture_data(tmp_path)
    if different_attributes:
        rows[1]['attributes']['color'] = 'black'
        write_rows(path, rows)
    original_attrs = [r['attributes'].copy() for r in rows]
    backend = PlanBackend(merge_plan(leaves))
    report = review.run(path, backend, skip_library=True)
    after = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(backend.calls) == 1
    assert 'parent_id encodes the complete hierarchy' in backend.calls[0][1]
    assert all(n['id'] in backend.calls[0][1] for n in leaves)
    assert parent['id'] in backend.calls[0][1]
    assert [r['instance_id'] for r in after] == ['i0', 'i1', 'i2']
    for before, row in zip(original_attrs, after):
        assert {k: v for k, v in before.items() if k != 'category'} == {
            k: v for k, v in row['attributes'].items() if k != 'category'}
    assert after[0]['category_node_id'] == after[1]['category_node_id'] == leaves[0]['id']
    assert report['clusters'] == (3 if different_attributes else 2)
    layout = json.loads((work / 'dedup_tree_layout.json').read_text())
    assert sorted(i for c in layout['clusters'] for i in c['member_ids']) == ['i0', 'i1', 'i2']
    assert all(n.get('is_fallback') or n['parent_id'] in {None, ROOT_ID, parent['id']} or n['id'] in {r['id'] for r in review._base_nodes()} for n in layout['nodes'])


def test_invalid_merge_id_fixed_node_or_cyclic_group_is_rejected(tmp_path):
    _, _, _, leaves, rows, _ = fixture_data(tmp_path)
    nodes, fixed = review.tree_from_rows(rows)
    for source in ('missing', ROOT_ID):
        plan = merge_plan(leaves)
        plan['merges'][0]['source_ids'][1] = source
        with pytest.raises(ValueError):
            review.validate_plan(plan, nodes, fixed)
    plan = merge_plan(leaves)
    plan['merges'].append({**plan['merges'][0], 'keep_id': leaves[1]['id']})
    with pytest.raises(ValueError):
        review.validate_plan(plan, nodes, fixed)
    broken = deepcopy(nodes)
    broken[leaves[0]['id']]['parent_id'] = leaves[0]['id']
    with pytest.raises(ValueError):
        review.validate_tree(broken, fixed)


def test_upper_concept_is_classified_per_instance_and_only_uncertain_image_is_sent(tmp_path):
    _, _, parent, leaves, rows, _ = fixture_data(tmp_path)
    rows[1]['category_path'] = deepcopy(rows[0]['category_path'])
    image = tmp_path / 'target.png'
    Image.new('RGB', (10, 10), 'white').save(image)
    rows[1]['best_quality_path'] = str(image)
    nodes, fixed = review.tree_from_rows(rows)
    plan = {'merges': [], 'refinements': [{'node_id': leaves[0]['id'],
            'candidate_ids': [leaves[2]['id']], 'reason': '上位概念'}], 'review': []}
    review.validate_plan(plan, nodes, fixed)

    class Backend:
        calls = 0

        def generate_json(self, images, prompt, max_new_tokens):
            self.calls += 1
            if images is None:
                return {'assignments': {'i0': {'target_id': leaves[2]['id']},
                                        'i1': {'target_id': 'UNRESOLVED'}}}, '{}'
            assert len(images) == 1
            return {'assignments': {'i1': {'target_id': 'NEW', 'new_type': {
                'name_en': 'specific type', 'name_zh': '具体类型',
                'definition_en': 'specific identity', 'definition_zh': '具体身份',
                'parent_id': parent['id'],
            }}}}, '{}'

    backend = Backend()
    after, result_nodes, records = review.apply_plan(rows, nodes, fixed, plan, backend)
    assert backend.calls == 2
    assert leaves[0]['id'] not in result_nodes
    assert after[0]['category_node_id'] == leaves[2]['id']
    assert after[1]['category_node_id'] != leaves[2]['id']
    assert after[1]['attributes_zh']['category'] == '具体类型'
    assert len(records) == 2


def test_unresolved_specific_identity_is_retained_and_marked(tmp_path):
    _, _, _, leaves, rows, _ = fixture_data(tmp_path)
    nodes, fixed = review.tree_from_rows(rows)
    plan = {'merges': [], 'refinements': [{'node_id': leaves[0]['id'],
            'candidate_ids': [leaves[1]['id']], 'reason': '过宽'}], 'review': []}

    class Backend:
        def generate_json(self, *args, **kwargs):
            return {'assignments': {'i0': {'target_id': 'UNRESOLVED'}}}, '{}'

    after, nodes, _ = review.apply_plan(rows, nodes, fixed, plan, Backend())
    assert len(after) == 3
    assert after[0]['category_review']['required']
    assert after[0]['category_node_id'] == leaves[0]['id']
    assert nodes[leaves[0]['id']]['category_review_required']


def test_snapshot_undo_restores_exact_files_and_rejects_later_edits(tmp_path):
    work, taxonomy, _, leaves, _, path = fixture_data(tmp_path)
    before = path.read_bytes(), taxonomy.dynamic_path.read_bytes(), (work / 'dedup_tree_layout.json').read_bytes()
    review.run(path, PlanBackend(merge_plan(leaves)), skip_library=True)
    completed = path.read_bytes()
    path.write_bytes(completed + b'\n')
    with pytest.raises(ValueError, match='新修改'):
        review.undo(work)
    assert path.read_bytes() == completed + b'\n'
    path.write_bytes(completed)
    review.undo(work)
    assert before == (path.read_bytes(), taxonomy.dynamic_path.read_bytes(), (work / 'dedup_tree_layout.json').read_bytes())
    assert not (work / 'whole_tree_dedup_state.json').exists()


def test_library_build_failure_rolls_back_annotations_and_library(tmp_path, monkeypatch):
    import dedup_tree
    import stage4_dedup
    work, taxonomy, _, leaves, _, path = fixture_data(tmp_path)
    library = tmp_path / 'new_library'
    library.mkdir()
    (library / 'index.json').write_text('{"original":true}')
    before = path.read_bytes(), taxonomy.dynamic_path.read_bytes(), (library / 'index.json').read_bytes()
    monkeypatch.setattr(review, 'WORK_DIR', work)
    monkeypatch.setattr(stage4_dedup, 'ATTR_CACHE', path)

    def fail(*args, **kwargs):
        (library / 'index.json').write_text('{"broken":true}')
        raise RuntimeError('build failed')

    monkeypatch.setattr(dedup_tree, 'rebuild_library', fail)
    with pytest.raises(RuntimeError, match='build failed'):
        review.run(path, PlanBackend(merge_plan(leaves)))
    assert before == (path.read_bytes(), taxonomy.dynamic_path.read_bytes(), (library / 'index.json').read_bytes())


def test_invalid_plan_never_changes_original_files(tmp_path):
    _, taxonomy, _, leaves, _, path = fixture_data(tmp_path)
    before = path.read_bytes(), taxonomy.dynamic_path.read_bytes()
    plan = merge_plan(leaves)
    plan['merges'][0]['keep_id'] = ROOT_ID
    with pytest.raises(ValueError):
        review.run(path, PlanBackend(plan), skip_library=True)
    assert before == (path.read_bytes(), taxonomy.dynamic_path.read_bytes())


def test_fixed_category_overlap_is_flagged_without_changing_fixed_structure(tmp_path):
    _, _, parent, _, rows, _ = fixture_data(tmp_path)
    nodes, fixed = review.tree_from_rows(rows)
    plan = {'merges': [], 'refinements': [], 'review': [
        {'node_id': parent['id'], 'reason': '大类边界存在交叉，需人工确认'}]}
    review.validate_plan(plan, nodes, fixed)
    after, result, _ = review.apply_plan(rows, nodes, fixed, plan, PlanBackend(plan))
    review.validate_tree(result, fixed)
    assert all(result[parent['id']][key] == value for key, value in fixed[parent['id']].items())
    assert result[parent['id']]['category_review_required']
    assert all(r['category_review']['required'] for r in after)


def test_review_page_and_job_command_use_whole_tree_action(tmp_path, monkeypatch):
    import viewer
    _, _, _, leaves, _, path = fixture_data(tmp_path)
    report = review.run(path, PlanBackend(merge_plan(leaves)), skip_library=True)
    monkeypatch.setattr(viewer, 'WORK_DIR', path.parent)
    page = viewer.category_review_record()
    assert '统一类型' in page.body.decode()
    assert report['run_id'] in page.body.decode()
    monkeypatch.setattr(viewer, 'JOBS', {})
    monkeypatch.setattr(viewer, 'LIBRARY_SYNC_STATE', {'running': False, 'thread': None})
    monkeypatch.setattr(viewer, '_unload_resident_sam3', lambda: None)
    commands = []

    class Process:
        def poll(self):
            return None

    def popen(command, **kwargs):
        commands.append(command)
        return Process()

    monkeypatch.setattr(viewer.subprocess, 'Popen', popen)
    viewer.start_vlm_pipeline_job(viewer.VlmRunRequest(tree_action='dedup'))
    assert commands[0][-1].endswith('whole_tree_category_dedup.py')
    assert not any('stage3_attribute' in part for part in commands[0])


def test_current_manual_placement_is_used_in_the_initial_tree(tmp_path):
    import dedup_tree
    _, _, _, leaves, rows, path = fixture_data(tmp_path)
    layout = dedup_tree.generate_layout(rows)
    first_cluster = next(c for c in layout['clusters'] if 'i0' in c['member_ids'])
    first_cluster['node_id'] = leaves[2]['id']
    tree_path = path.parent / 'dedup_tree_layout.json'
    tree_path.write_text(json.dumps(layout))
    prepared, nodes, fixed = review.prepare_tree(rows, tree_path)
    assert prepared[0]['category_path'][-1]['id'] == leaves[2]['id']
    assert leaves[0]['id'] in nodes
    first_cluster['node_id'] = ROOT_ID
    tree_path.write_text(json.dumps(layout))
    prepared, nodes, fixed = review.prepare_tree(rows, tree_path)
    assert prepared[0]['category_path'] == [nodes[ROOT_ID]]
    review.validate_plan({'merges': [], 'refinements': [], 'review': []}, nodes, fixed)
