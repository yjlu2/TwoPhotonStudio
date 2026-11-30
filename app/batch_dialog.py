"""Explicit cross-folder FOV grouping and workflow replay controls."""
import copy
import json
from pathlib import Path
import time
import uuid
from functools import partial
from PyQt5 import QtCore, QtGui, QtWidgets as Q
import backend as B
from copyable_paths import PathTable
from batch_engine import run_batch,validate_jobs,mark_interrupted
from workflow_recipe import current_recipe,validate_recipe,save_json,describe_recipe


class BatchDialog(Q.QDialog):
    def __init__(self,owner,stack_dialog,recipe=None):
        super().__init__(owner)
        self.owner=owner;self.stack_dialog=stack_dialog
        self.setWindowTitle('Batch workflow');self.resize(1120,710)
        self.recipe=copy.deepcopy(recipe) if recipe else current_recipe(owner.config(),owner.detector.currentText().lower())
        self.jobs=[];self.rows=[];self.folder=None;self.running=False;self.edit_controls=[]
        root=Q.QVBoxLayout(self)
        note=Q.QLabel('Each dataset is one FOV / plane / channel. Add its TIFF stacks from any folders and check their frame order.\n'
                      'Automatic steps run sequentially. Manual ROI edits and cell labels are not replayed; review each result afterwards.')
        note.setWordWrap(True);root.addWidget(note)
        line=Q.QHBoxLayout();root.addLayout(line)
        self.add_button(line,'Load workflow...',self.load_workflow)
        self.add_button(line,'Use current settings',self.use_settings)
        self.add_button(line,'Save workflow...',self.save_workflow)
        self.recipe_label=Q.QLabel();line.addWidget(self.recipe_label,1)
        self.preview=Q.QPlainTextEdit();self.preview.setReadOnly(True);self.preview.setMaximumHeight(135)
        root.addWidget(self.preview)
        self.table=PathTable();self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(['Dataset','Stacks','Source paths / frame order','Output','Status / step'])
        self.table.setEditTriggers(Q.QAbstractItemView.NoEditTriggers);root.addWidget(self.table,1)
        line=Q.QHBoxLayout();root.addLayout(line)
        self.add_button(line,'Add dataset...',lambda:self.edit_group(None))
        self.add_button(line,'Edit dataset...',self.edit_selected)
        self.add_button(line,'Remove selected',self.remove_selected)
        self.add_button(line,'Load group list...',self.load_groups)
        self.add_button(line,'Save group list...',self.save_groups)
        prefs=QtCore.QSettings(str(B.STATE/'preferences.ini'),QtCore.QSettings.IniFormat)
        initial=prefs.value('batch/output_parent',prefs.value('import/last_output_parent',str(B.HERE)),type=str)
        line=Q.QHBoxLayout();root.addLayout(line);line.addWidget(Q.QLabel('Batch output parent'))
        self.output=Q.QLineEdit(initial);self.edit_controls.append(self.output);line.addWidget(self.output,1)
        self.add_button(line,'Browse...',self.browse_output)
        line=Q.QHBoxLayout();root.addLayout(line)
        self.status=Q.QLabel('Ready. Each Start creates a new batch folder; previous results are retained.');line.addWidget(self.status,1)
        self.start=Q.QPushButton('Start batch');self.start.clicked.connect(lambda:owner.guard(self.start_batch));line.addWidget(self.start)
        self.stop=Q.QPushButton('Stop');self.stop.setEnabled(False);self.stop.clicked.connect(owner.stop_step);line.addWidget(self.stop)
        line=Q.QHBoxLayout();root.addLayout(line)
        self.open_result=Q.QPushButton('Open selected session')
        self.open_result.clicked.connect(lambda:owner.guard(self.open_selected));line.addWidget(self.open_result)
        self.open_log=Q.QPushButton('Open selected log')
        self.open_log.clicked.connect(lambda:owner.guard(self.open_selected_log));line.addWidget(self.open_log)
        self.report_path=Q.QLineEdit();self.report_path.setReadOnly(True);line.addWidget(self.report_path,1)
        close=Q.QPushButton('Close');close.clicked.connect(self.close);line.addWidget(close)
        self.update_recipe();self.update_table()

    def add_button(self,layout,title,fn):
        button=Q.QPushButton(title);layout.addWidget(button)
        button.clicked.connect(lambda checked=False:self.owner.guard(fn));self.edit_controls.append(button)
        return button

    def update_recipe(self):
        validate_recipe(self.recipe)
        self.preview.setPlainText(describe_recipe(self.recipe))
        self.recipe_label.setText(f'{len(self.recipe["steps"])} automatic steps')

    def load_workflow(self):
        path,_=Q.QFileDialog.getOpenFileName(self,'Load recorded workflow','','Workflow JSON (*.json)')
        if path:self.recipe=validate_recipe(json.loads(Path(path).read_text(encoding='utf-8-sig')));self.update_recipe()

    def use_settings(self):
        self.recipe=current_recipe(self.owner.config(),self.owner.detector.currentText().lower());self.update_recipe()

    def save_workflow(self):
        path,_=Q.QFileDialog.getSaveFileName(self,'Save workflow','workflow.json','Workflow JSON (*.json)')
        if path:save_json(path,validate_recipe(self.recipe))

    def edit_selected(self):
        row=self.table.currentRow()
        if row<0:raise ValueError('Batch workflow: select one dataset to edit.')
        self.edit_group(row)

    def edit_group(self,row):
        previous=self.jobs[row] if row is not None else None
        dialog=self.stack_dialog([],self)
        dialog.setWindowTitle('Dataset TIFF stacks - one FOV')
        for path in previous['files'] if previous else []:dialog.files.addItem(path)
        top=Q.QHBoxLayout();top.addWidget(Q.QLabel('Dataset name'))
        name=Q.QLineEdit(previous['name'] if previous else f'Dataset_{len(self.jobs)+1:02d}')
        top.addWidget(name);dialog.layout().insertLayout(0,top)
        if not dialog.exec_():return
        group=dict(id=previous['id'] if previous else uuid.uuid4().hex,name=name.text().strip(),files=dialog.paths())
        validate_jobs([group])
        if previous is None:self.jobs.append(group)
        else:self.jobs[row]=group
        self.rows=[];self.update_table()

    def remove_selected(self):
        for row in sorted({i.row() for i in self.table.selectionModel().selectedRows()},reverse=True):del self.jobs[row]
        self.rows=[];self.update_table()

    def load_groups(self):
        path,_=Q.QFileDialog.getOpenFileName(self,'Load dataset groups','','Batch group JSON (*.json)')
        if not path:return
        payload=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if not isinstance(payload,dict) or payload.get('format')!='twophoton-batch-jobs-v1':
            raise ValueError('Batch workflow: choose a valid group-list JSON.')
        self.jobs=validate_jobs(payload['groups']);self.rows=[];self.update_table()

    def save_groups(self):
        validate_jobs(self.jobs)
        path,_=Q.QFileDialog.getSaveFileName(self,'Save dataset groups','batch_jobs.json','Batch group JSON (*.json)')
        if path:save_json(path,dict(format='twophoton-batch-jobs-v1',groups=self.jobs))

    def update_table(self):
        statuses={r['id']:r for r in self.rows}
        self.table.setRowCount(len(self.jobs))
        for row,group in enumerate(self.jobs):
            report=statuses.get(group['id'],{})
            values=[group['name'],str(len(group['files'])),'\n'.join(group['files']),report.get('output',''),
                    (report.get('status','ready')+' '+report.get('step','')).strip()]
            for col,value in enumerate(values):
                item=Q.QTableWidgetItem(value)
                item.setToolTip(report.get('error') if col==4 and report.get('error') else value)
                self.table.setItem(row,col,item)
        self.table.setColumnWidth(0,140);self.table.setColumnWidth(1,55)
        self.table.setColumnWidth(2,350);self.table.setColumnWidth(3,260)
        self.table.horizontalHeader().setStretchLastSection(True)

    def browse_output(self):
        path=Q.QFileDialog.getExistingDirectory(self,'Select batch output parent',self.output.text())
        if path:self.output.setText(path)

    def set_running(self,running):
        self.running=running
        for control in self.edit_controls:control.setEnabled(not running)
        self.start.setEnabled(not running);self.stop.setEnabled(running);self.open_result.setEnabled(not running)

    def start_batch(self):
        if self.owner.worker and self.owner.worker.isRunning():return
        if self.owner.workflow_recorder.active:
            raise ValueError('Batch workflow: finish or discard the current recording first.')
        validate_recipe(self.recipe);validate_jobs(self.jobs)
        parent=Path(self.output.text()).expanduser()
        if not parent.is_dir():raise ValueError('Batch workflow: choose an existing output parent folder.')
        self.folder=parent/('Batch_'+time.strftime('%Y%m%d-%H%M%S')+'_'+uuid.uuid4().hex[:8])
        self.rows=[];self.set_running(True);self.status.setText('Batch running. Progress and detailed logs appear in the main Processing log.')
        self.report_path.setText(str(self.folder/'batch_report.csv'))
        prefs=QtCore.QSettings(str(B.STATE/'preferences.ini'),QtCore.QSettings.IniFormat)
        prefs.setValue('batch/output_parent',str(parent));prefs.sync()
        self.owner.run(partial(run_batch,copy.deepcopy(self.recipe),copy.deepcopy(self.jobs),str(self.folder)),self.batch_done)
        worker=self.owner.worker
        worker.progress.connect(self.batch_progress);worker.stopped.connect(self.batch_stopped)
        worker.failed.connect(self.batch_failed)
        worker.finished.connect(lambda:self.owner.guard(self.batch_finished))

    def batch_progress(self,event):
        self.rows=event['rows'];self.update_table()
        completed=sum(row['status']=='complete' for row in self.rows)
        failed=sum(row['status']=='failed' for row in self.rows)
        self.status.setText(f'Completed {completed}/{len(self.jobs)} | Failed {failed} | See main Processing log for the current step.')

    def batch_done(self,result):
        self.rows=result['rows'];self.update_table()
        self.status.setText(f'Batch finished: {result["complete"]} complete, {result["failed"]} failed. Review cell labels in each session.')
        self.owner.banner.setText(self.status.text())

    def batch_stopped(self):
        if self.folder and self.folder.is_dir():
            try:mark_interrupted(self.folder)
            except OSError:pass
        self.status.setText('Batch stopped. Completed datasets are retained; unfinished groups can be run again in a new batch.')

    def batch_failed(self,message,path):
        self.status.setText('Batch aborted. Completed datasets are retained. Diagnostic log: '+path)

    def batch_finished(self):
        self.set_running(False)
        if self.folder and (self.folder/'batch_report.json').is_file():
            self.rows=json.loads((self.folder/'batch_report.json').read_text(encoding='utf-8'))['datasets']
            self.update_table()

    def open_selected(self):
        row=self.table.currentRow()
        if row<0:raise ValueError('Batch workflow: select a completed dataset.')
        report=next((r for r in self.rows if r['id']==self.jobs[row]['id']),{})
        path=Path(report.get('output',''))/'session.npy'
        if not path.is_file():raise ValueError('Batch workflow: this dataset has no saved session yet.')
        self.owner.load_session_path(str(path))

    def open_selected_log(self):
        row=self.table.currentRow()
        if row<0:raise ValueError('Batch workflow: select a dataset with a log.')
        report=next((r for r in self.rows if r['id']==self.jobs[row]['id']),{})
        path=Path(report.get('log',''))
        if not path.is_file():raise ValueError('Batch workflow: this dataset has no log yet.')
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def closeEvent(self,event):
        if self.running:
            self.status.setText('Use Stop and wait for processing to finish before closing this window.');event.ignore();return
        super().closeEvent(event)

    def reject(self):
        if self.running:
            self.status.setText('Use Stop and wait for processing to finish before closing this window.');return
        super().reject()
