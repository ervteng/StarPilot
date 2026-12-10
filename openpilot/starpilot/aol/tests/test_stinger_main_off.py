"""Stinger openpilot long: MAIN off ends cruise but keeps natively permitted AOL steering."""
import pytest
from opendbc.car import structs
from opendbc.car.hyundai.classic_long_aol import aol_word
from opendbc.car.hyundai.values import CAR
from openpilot.cereal import log
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.starpilot.aol.tests.test_classic_long_profiles import params
from openpilot.starpilot.aol.transport_pause import TransportPauseFeedback
from openpilot.starpilot.car.hyundai.aol import lateral_cruise_available, policy_for, stinger_main_lateral
from openpilot.starpilot.tests.test_ford_reverse_intent import NOW, PRODUCER, change, native_change, sample


def marked(identity):
  cp = params(identity, lda=True)
  cp.safetyConfigs[0].safetyParam = aol_word(cp)
  cp.alternativeExperience = 32
  return cp


@pytest.mark.parametrize('identity,required', [(CAR.KIA_STINGER_2022, False), (CAR.KIA_STINGER, True), (CAR.HYUNDAI_SONATA, True)])
def test_only_stinger_2022_aol_works_without_main(identity, required):
  for cp in (params(identity, lda=True), marked(identity)):
    assert policy_for(cp).cruise_main_required == required


@pytest.mark.parametrize('fault', ['none', 'other_car', 'main_still_on', 'native_lat', 'event_soft', 'event_immediate', 'event_user',
                                   'brake', 'gas', 'door', 'belt', 'gear', 'can', 'acc', 'unlatched'])
def test_main_off_while_engaged_keeps_only_a_healthy_lateral_owner(fault):
  cp = marked(CAR.HYUNDAI_SONATA if fault == 'other_car' else CAR.KIA_STINGER_2022)
  cs = structs.CarState(canValid=True, gearShifter='drive', vEgo=15.)
  cs.cruiseState.available = True
  feedback = TransportPauseFeedback(cp)
  sm, _ = sample(cp, NOW, NOW, 1)
  event = sm.messages['onroadEvents'].as_builder()
  event.onroadEvents = []
  sm.messages['onroadEvents'] = event.as_reader()
  assert not feedback.observe(sm, cp, cs, NOW, latched=True, intent_producer_session=PRODUCER)
  now = NOW + 10_000_000
  sm, native = sample(cp, now, now, 2, event_stamp=now)
  native = native_change(sm, native, requestedLongitudinal=True, **({'lateralAllowed': False} if fault == 'native_lat' else {}))
  for field, value in (('mode', 'combined'), ('desiredLongitudinal', True), ('longitudinalActive', True)):
    change(sm, 'aolAxisState', lambda axis, f=field, v=value: setattr(axis, f, v))
  name = log.OnroadEvent.EventName.buttonCancel if fault == 'event_user' else log.OnroadEvent.EventName.wrongCarMode
  change(sm, 'onroadEvents', lambda events: setattr(events[0], 'name', name))
  if fault in ('event_soft', 'event_immediate'):
    change(sm, 'onroadEvents', lambda events: setattr(events[0], 'softDisable' if fault == 'event_soft' else 'immediateDisable', True))
  cs.cruiseState.available = fault == 'main_still_on'
  changes = {'brake': ('brakePressed', True), 'gas': ('gasPressed', True), 'door': ('doorOpen', True), 'belt': ('seatbeltUnlatched', True),
             'gear': ('gearShifter', structs.CarState.GearShifter.park), 'can': ('canValid', False), 'acc': ('accFaulted', True)}
  if fault in changes:
    setattr(cs, *changes[fault])
  result = feedback._native_long_withdrawal_lateral_current(sm, cp, cs, sm['aolAxisState'], now,
                                                            latched=fault != 'unlatched', producer=PRODUCER)
  assert (result is not None) == (fault == 'none')


@pytest.mark.parametrize('identity,with_aol,fault,expected', [(CAR.KIA_STINGER_2022, True, False, True), (CAR.KIA_STINGER_2022, True, True, False),
                                                          (CAR.KIA_STINGER_2022, False, False, False), (CAR.HYUNDAI_SONATA, True, False, False)])
def test_main_off_leaves_only_the_acc_fault_check_for_steering(identity, with_aol, fault, expected):
  cp = marked(identity) if with_aol else params(identity, lda=True)
  assert stinger_main_lateral(cp) == (identity == CAR.KIA_STINGER_2022 and with_aol)
  cs = structs.CarState(accFaulted=fault)
  assert lateral_cruise_available(cp, cs) == expected
  cs.cruiseState.available = True
  assert lateral_cruise_available(cp, cs)


@pytest.mark.parametrize('identity,enabled,button,fault,mode_error', [
  (CAR.KIA_STINGER_2022, False, False, False, False),  # driving with MAIN off
  (CAR.KIA_STINGER_2022, True, False, False, True),    # MAIN pressed while engaged: cruise must end
  (CAR.KIA_STINGER_2022, False, True, False, True),    # an engage request must be refused
  (CAR.KIA_STINGER_2022, False, False, True, True),    # the car's own ACC fault
  (CAR.HYUNDAI_SONATA, False, False, False, True),
])
def test_main_off_is_a_mode_error_only_when_it_must_end_or_refuse_cruise(identity, enabled, button, fault, mode_error):
  sd = SelfdriveD(CP=marked(identity).as_reader())
  sd.enabled = enabled
  cs = structs.CarState.new_message(canValid=True, gearShifter='drive', buttonEnable=button, accFaulted=fault)
  sd._update_car_event_sample(cs.as_reader(), cs.as_reader())
  assert (log.OnroadEvent.EventName.wrongCarMode in sd.events.names) == mode_error
