"""Project and output checks on simulated CryoSPARC controllers."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, call, patch

import cs_bridge as cs
from inspector_choices import check, projects, settings


def output(kind, n, *slots, results=()):
    return Obj(type=kind, num_items=n, slots=[Obj(name=s) for s in slots],
               results=[Obj(name=s) for s in results])


class ChooserMetadataTests(unittest.TestCase):
    def setUp(self):
        self.auth = cs.Login('https://scope.example:39000', 'test@example.invalid')
        self.client = Mock()
        login = patch.object(cs, 'client', return_value=(self.client, 'v5.1'))
        self.connect = login.start()
        self.addCleanup(login.stop)
        self.picks = Mock(status='completed', outputs={
            'first': output('particle', 120, 'location', results=['alignments3D']),
            'second': output('particle', 50, 'alignments2D', results=['location']),
            'empty': output('particle', 0, 'location'),
            'scores': output('particle', 80, 'pick_stats'),
            'volume': output('volume', 1, 'location'),
        })
        self.fields = Mock(status='completed', outputs={
            'original': output('exposure', 40, cs.RAW),
            'paired': output('exposure', 30, cs.RAW, results=[cs.DENOISED]),
            'no_original': output('exposure', 10, cs.DENOISED),
        })
        self.project = self.client.find_project.return_value
        self.project.find_job.side_effect = {'J2': self.picks, 'J3': self.fields}.__getitem__
        self.form = dict(project=' p1 ', particles='2', micrographs=' j3 ', diameter=240)

    def test_visible_projects(self):
        self.client.find_projects.return_value = iter([
            Obj(uid='P11', title=' One '), Obj(uid='invalid', title='Skip'),
            Obj(uid='P2', title=None), Obj(uid='P4', title='Four', owner='private'),
            Obj(uid='P4', title='Four')])
        self.assertEqual(projects(self.auth), [
            dict(project='P2', title=''), dict(project='P4', title='Four'), dict(project='P11', title='One')])
        self.connect.assert_called_once_with(self.auth)
        self.client.find_project.assert_not_called()

    def test_sdk_errors_are_private(self):
        def pages():
            yield Obj(uid='P1', title='unreleased')
            raise RuntimeError('private connection data')

        self.client.find_projects.return_value = pages()
        with self.assertRaisesRegex(RuntimeError, 'Enter a project ID') as error:
            projects(self.auth)
        self.assertNotIn('private', str(error.exception))
        for method, key in [(self.project.find_job, 'J2'), (self.client.find_project, 'P1')]:
            method.side_effect = ValueError('private connection data')
            with self.assertRaisesRegex(ValueError, key) as error:
                check(self.auth, settings(self.form))
            self.assertNotIn('private', str(error.exception))

    def test_settings_are_bounded_to_the_form(self):
        self.assertEqual(settings(dict(self.form, denoised='  ', review_name='')),
                         dict(project='P1', particles='J2', micrographs='J3', diameter=240.,
                              alignment='stored', read_only=False, metrics=None, denoised=None,
                              review_name=None, preview_fields=None))
        options = settings(dict(self.form, alignment='3d', review_name=' first-review_2 ',
                                read_only=False, preview_fields=16), read_only=True)
        self.assertTrue(options['read_only'])
        self.assertEqual(options['alignment'], '3D')
        self.assertEqual(options['preview_fields'], 16)
        self.assertEqual(options['review_name'], 'first-review_2')
        self.assertTrue(settings(dict(self.form, read_only=True))['read_only'])
        bad = dict(project=['P0', [], 'P 2'], particles=[None, '', 'J2/bad', True],
                   micrographs=[' ', 0], denoised=[{}], metrics=[False],
                   diameter=[0, -10, True, float('nan'), float('inf'), '240', 10**400],
                   preview_fields=[False, -2, 0, 2.5, '8'], alignment=['raw', None],
                   read_only=[0, 'false'], review_name=['../escape', 'x'*49, 3],
                   instance_info=['credentials.json'], project_dir=['/tmp'], data=['/tmp'])
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    settings({**self.form, key: value})
        with self.assertRaises(ValueError):
            settings([])
        self.connect.assert_not_called()

    def test_choices_use_metadata_only_and_reuse_each_job(self):
        options = settings(dict(self.form, metrics='J2:scores', denoised=3))
        self.assertEqual(check(self.auth, options), {
            'particles': [dict(endpoint='J2:first', count=120), dict(endpoint='J2:second', count=50)],
            'micrographs': [dict(endpoint='J3:original', count=40), dict(endpoint='J3:paired', count=30)],
            'denoised': [dict(endpoint='J3:paired', count=30)],
            'metrics': [dict(endpoint='J2:scores', count=80)]})
        self.connect.assert_called_once_with(self.auth)
        self.client.find_project.assert_called_once_with('P1')
        self.assertEqual(self.project.find_job.call_args_list, [call('J2'), call('J3')])
        for job in (self.picks, self.fields):
            job.load_output.assert_not_called()
        self.project.create_external_job.assert_not_called()

    def test_alignment_and_explicit_outputs(self):
        for alignment, group in [('2D', 'second'), ('3D', 'first')]:
            result = check(self.auth, settings(dict(self.form, alignment=alignment, micrographs='J3:original')))
            self.assertEqual(set(result), {'particles', 'micrographs'})
            self.assertEqual([row['endpoint'] for row in result['particles']], ['J2:' + group])
            self.assertEqual(result['micrographs'], [dict(endpoint='J3:original', count=40)])
        for changes in [dict(particles='J2:empty'), dict(particles='J2:second', alignment='3D'),
                        dict(particles='J2:scores'), dict(particles='J3'), dict(denoised='J3:original'),
                        dict(micrographs='J3:no_original'), dict(metrics='J3')]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(self.auth, settings(dict(self.form, **changes)))
        self.picks.status = 'running'
        with self.assertRaisesRegex(ValueError, 'completed'):
            check(self.auth, settings(self.form))

    def test_links_are_ids_on_the_connected_project_and_server(self):
        for link in ['https://other.example/projects/P1/jobs/J2',
                     self.auth.url + '/browse/#job(P5-J2)', 'https://name:pass@scope.example/P1/J2']:
            with self.subTest(link=link), self.assertRaises(ValueError):
                check(self.auth, settings(dict(self.form, particles=link)))
        self.connect.assert_not_called()
        result = check(self.auth, settings(dict(
            self.form, particles=self.auth.url + '/browse/P1-W3-J*#job(P1-J2)',
            micrographs=self.auth.url + '/projects/P1/workspaces/W2/jobs/J3')))
        self.assertEqual(self.project.find_job.call_args_list, [call('J2'), call('J3')])
        self.assertEqual(set(result), {'particles', 'micrographs'})


if __name__ == '__main__':
    unittest.main()
